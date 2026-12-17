"""One runner per step kind, each calling the platform's own HTTP API.

Runners take the param names of ``step_catalog`` and translate them into the
exact request each endpoint expects:

==========  ======================================  ==========================================
kind        endpoint                                output
==========  ======================================  ==========================================
parse       POST /v1/documents/parse (multipart)    ``{text, markdown, pages, page_count, ...}``
chunk       POST /v1/documents/chunk                ``{chunks, count, stats}``
embed       POST /v1/documents/embed                ``{model, dimensions, count, items, ...}``
extract     POST /v1/extract/text (or /file)        ``{data, schema_name, validation, ...}``
pii_detect  POST /v1/security/pii/detect            ``{spans, counts, analyzers}``
anonymize   POST /v1/security/anonymize             ``{text, items, vault_token, data?}``
guardrails  POST /v1/security/guardrails/check      the verdict; ``block`` fails the step
chat        POST /v1/chat/completions               the completion plus ``text``
agent       POST /v1/agents/{name}/chat/completions the completion plus ``text``
http        any outbound URL                        ``{status_code, body}``
==========  ======================================  ==========================================

An ``input`` param usually holds a whole earlier output (``{{steps.parse.output}}``);
text-taking steps read its ``text`` / ``markdown`` / ``pages`` / ``chunks`` / ``data``.

A document (parse ``document``; an embed or extract ``input`` that is a file) is one of:

* a stored file ``{"name": "inv.pdf", "relkey": "<key>", "media_type": ...}``, read
  from the artifact store (what triggers put in ``{{input._trigger.files.0}}``;
  a list of them means its first file), only if the run's tenant owns the key;
* ``{"filename": "inv.pdf", "content_b64": "<base64>"}`` (the embed API's file shape);
* a ``data:<mime>;base64,<...>`` URI;
* a platform artifact path, ``/v1/studio/artifacts/<id>``, read through the API
  as the run's tenant (another tenant's id is a 404, hence a step error);
* an ``https://`` URL, downloaded with a GET. The egress policy
  (``docie_bench.platform.egress``) decides which hosts may be fetched;
  redirects are not followed, the body is capped at the upload limit and its
  type must be an allowed upload type.

The filename (else URL path or MIME type) gives the suffix the parser validates.

Calls go in-process (httpx ASGI transport against ``docie_bench.api.app``)
unless ``DOCIE_WORKFLOW_API_BASE_URL`` points at a running API. Requests carry
``DOCIE_WORKFLOW_API_KEY``, else the first configured ``API_KEYS`` key, so the
tenant guard admits them when auth is on, plus ``x-docie-on-behalf-of: <tenant>``
naming the tenant that started the run: with an operator key, quota, audit and
usage are charged to that tenant rather than to the service key.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import importlib
import json
import mimetypes
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from docie_bench.platform import egress
from docie_bench.platform.workflows.executor import Runners, StepError, StepRunner

PARSE_ROUTE = "/v1/documents/parse"
PARSE_STRATEGIES_ROUTE = "/v1/documents/parse/strategies"
CHUNK_ROUTE = "/v1/documents/chunk"
EMBED_ROUTE = "/v1/documents/embed"
EXTRACT_TEXT_ROUTE = "/v1/extract/text"
EXTRACT_FILE_ROUTE = "/v1/extract/file"
PII_ROUTE = "/v1/security/pii/detect"
ANONYMIZE_ROUTE = "/v1/security/anonymize"
GUARDRAILS_ROUTE = "/v1/security/guardrails/check"
CHAT_ROUTE = "/v1/chat/completions"
TRANSCRIBE_ROUTE = "/v1/audio/transcriptions"
# A cold speech deployment answers 202 while it loads; wait this many times.
TRANSCRIBE_LOAD_RETRIES = 10
ARTIFACT_PREFIX = "/v1/studio/artifacts/"

_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
# Whole-exchange deadlines for outbound calls: httpx timeouts are per read.
FETCH_DEADLINE_SECONDS = 120.0
HTTP_STEP_DEADLINE_SECONDS = 300.0
_ARTIFACT_PATH = re.compile(r"/v1/studio/artifacts/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*")
# A step param must stay one path segment of the platform API.
_NOT_A_SEGMENT = re.compile(r"[/\\?#%]|^\.{1,2}$")
_HTTP_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
_DATA_URI = re.compile(r"^data:([\w.+-]+/[\w.+-]+)?(?:;[^,;]*)*;base64,(.*)$", re.DOTALL)

# Catalog parse strategies -> parse backends, first available wins.
_PARSE_BACKENDS: dict[str, tuple[str, ...]] = {
    "text": ("liteparse",),
    "ocr": ("paddleocr", "tesseract"),
    "vlm": ("xiaomi", "minicpm"),
}
# Catalog anonymize operators -> endpoint operator names.
_ANONYMIZE_OPS = {"replace": "placeholder", "mask": "mask", "hash": "hash", "redact": "redact"}

ClientFactory = Callable[[], httpx.AsyncClient]


def _service_key() -> str | None:
    explicit = os.getenv("DOCIE_WORKFLOW_API_KEY", "").strip()
    if explicit:
        return explicit
    from docie_bench.security import parse_api_keys
    from docie_bench.settings import get_settings

    keys = parse_api_keys(get_settings().api_keys.get_secret_value())
    return next(iter(keys), None)


def platform_client(tenant_id: str | None = None) -> httpx.AsyncClient:
    from docie_bench.security import ON_BEHALF_OF_HEADER

    headers = {}
    key = _service_key()
    if key:
        headers["x-api-key"] = key
    if tenant_id:
        headers[ON_BEHALF_OF_HEADER] = tenant_id
    base_url = os.getenv("DOCIE_WORKFLOW_API_BASE_URL", "").strip()
    if base_url:
        return httpx.AsyncClient(base_url=base_url, headers=headers, timeout=_TIMEOUT)
    from docie_bench.api import app

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://platform.internal",
        headers=headers,
        timeout=_TIMEOUT,
    )


def _default_fetch_client() -> httpx.AsyncClient:
    return egress.async_client(_TIMEOUT)


def _upload_limits() -> tuple[int, set[str]]:
    from docie_bench.settings import get_settings

    settings = get_settings()
    return settings.max_upload_bytes, settings.allowed_mime_types


async def _outbound(
    fetch: ClientFactory,
    method: str,
    url: str,
    *,
    label: str,
    deadline: float,
    limit: int,
    **kwargs: Any,
) -> httpx.Response:
    """One request to a caller-supplied URL: egress-checked, no redirect
    followed, the body read up to ``limit`` bytes within ``deadline`` seconds."""
    try:
        await egress.acheck_url(url)
    except egress.EgressError as exc:
        raise StepError(f"{label}: {url} is not an allowed destination ({exc})") from exc
    try:
        async with asyncio.timeout(deadline):
            async with fetch() as client:
                request = client.build_request(method, url, **kwargs)
                response = await client.send(request, stream=True, follow_redirects=False)
                try:
                    if response.is_redirect or 300 <= response.status_code < 400:
                        raise StepError(
                            f"{label}: {url} redirects to {egress.redirect_target(response)} "
                            f"(HTTP {response.status_code}); redirects are not followed"
                        )
                    body = await egress.read_capped(response, limit)
                finally:
                    await response.aclose()
    except TimeoutError as exc:
        raise StepError(f"{label}: {url} did not answer within {deadline:.0f}s") from exc
    except egress.BodyTooLargeError as exc:
        raise StepError(
            f"{label}: the response of {url} exceeds the {limit // (1024 * 1024)} MB limit"
        ) from exc
    except httpx.HTTPError as exc:
        raise StepError(f"{label}: {url} could not be reached ({exc})") from exc
    # The body is already decoded: drop the headers that describe its encoding.
    headers = [
        (k, v)
        for k, v in response.headers.multi_items()
        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
    ]
    return httpx.Response(response.status_code, headers=headers, content=body)


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or response.reason_phrase
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("error") or body
        if isinstance(detail, dict):
            detail = detail.get("message") or detail
        return str(detail)[:500]
    return str(body)[:500]


def _json_or_text(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _check(response: httpx.Response, label: str) -> Any:
    if response.status_code in (404, 405, 501) and not response.headers.get("X-Docie-Error"):
        raise StepError(f"{label} is not available on this platform (HTTP {response.status_code})")
    if response.status_code >= 400:
        raise StepError(f"{label} failed (HTTP {response.status_code}): {_detail(response)}")
    if response.status_code == 202:
        raise StepError(f"{label}: the model is still loading (HTTP 202); retry the run shortly")
    return _json_or_text(response)


def _dict(body: Any, label: str) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise StepError(f"{label} returned an unexpected body: {str(body)[:200]}")
    return body


# ------------------------------------------------------------------ inputs


def _join_pages(pages: list[Any]) -> str:
    parts = []
    for page in pages:
        if isinstance(page, dict):
            parts.append(str(page.get("markdown") or page.get("text") or ""))
        elif isinstance(page, str):
            parts.append(page)
    return "\n\n".join(p for p in parts if p)


def text_of(value: Any) -> str:
    """The text a step reads from ``value`` (a string or an earlier step's output)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "markdown"):
            if isinstance(value.get(key), str) and value[key]:
                return str(value[key])
        if isinstance(value.get("pages"), list):
            joined = _join_pages(value["pages"])
            if joined:
                return joined
        if isinstance(value.get("chunks"), list):
            return "\n\n".join(text_of(c) for c in value["chunks"])
        if "data" in value:
            return json.dumps(value["data"], ensure_ascii=False, default=str)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n\n".join(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _structured(value: Any) -> Any | None:
    """Structured data to anonymize as JSON (an extract output's ``data``, a plain dict)."""
    if isinstance(value, dict):
        if isinstance(value.get("data"), dict | list):
            return value["data"]
        if any(k in value for k in ("text", "markdown", "pages", "chunks")):
            return None
        return value
    if isinstance(value, list) and not all(isinstance(v, str) for v in value):
        return value
    return None


@dataclass(frozen=True)
class Document:
    filename: str
    content: bytes
    content_type: str


def is_document_ref(value: Any) -> bool:
    if isinstance(value, list):
        return bool(value) and isinstance(value[0], dict) and is_document_ref(value[0])
    if isinstance(value, dict):
        return "content_b64" in value or isinstance(value.get("relkey"), str)
    if isinstance(value, str):
        ref = value.strip()
        return not any(c.isspace() for c in ref) and ref.startswith(
            ("data:", ARTIFACT_PREFIX, "http://", "https://")
        )
    return False


def _audio_named(doc: Document) -> Document:
    """Give an audio file the suffix the transcription endpoint checks: a
    name derived from a MIME type (a ``data:`` URI) can be ``document`` or
    ``document.weba``."""
    from docie_bench.audio import _MIME_ALIASES, AUDIO_MIME_BY_SUFFIX

    leaf = doc.filename.rsplit("/", 1)[-1]
    suffix = "." + leaf.rsplit(".", 1)[-1].lower() if "." in leaf else ""
    if suffix in AUDIO_MIME_BY_SUFFIX:
        return doc
    mime = doc.content_type.split(";")[0].strip().lower()
    mime = _MIME_ALIASES.get(mime, mime)
    for known, known_mime in AUDIO_MIME_BY_SUFFIX.items():
        if known_mime == mime:
            stem = leaf.rsplit(".", 1)[0] if "." in leaf else leaf
            return Document(f"{stem or 'audio'}{known}", doc.content, mime)
    return doc


def _filename_for(name: str, content_type: str) -> str:
    leaf = name.rsplit("/", 1)[-1]
    if "." in leaf:
        return leaf
    ext = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ""
    return f"{leaf or 'document'}{ext}"


async def _load_stored(ref: dict[str, Any], tenant_id: str | None) -> Document:
    """A trigger's file (``{name, relkey, media_type, ...}``) from the artifact store,
    only when the run's tenant owns it (``run_store.record_file_owner``)."""
    from docie_bench.platform.workflows import run_store
    from docie_bench.studio.store import default_blob_store

    relkey = str(ref["relkey"])
    owned = bool(tenant_id) and await asyncio.to_thread(
        run_store.owns_file, relkey, str(tenant_id)
    )
    if not owned:
        raise StepError(f"stored file {relkey} is not available to this run's tenant")
    try:
        raw = await asyncio.to_thread(default_blob_store().read, relkey)
    except (FileNotFoundError, ValueError) as exc:
        raise StepError(f"stored file {relkey} is not in the artifact store") from exc
    name = str(ref.get("name") or ref.get("filename") or relkey)
    mime = str(ref.get("media_type") or mimetypes.guess_type(name)[0] or "application/octet-stream")
    return Document(_filename_for(name, mime), raw, mime)


def _disposition_filename(response: httpx.Response) -> str | None:
    match = re.search(r'filename="?([^";]+)"?', response.headers.get("content-disposition", ""))
    return unquote(match.group(1)) if match else None


async def load_document(
    value: Any,
    platform: ClientFactory,
    fetch: ClientFactory,
    *,
    tenant_id: str | None = None,
) -> Document:
    """Resolve a document reference (see the module docstring) to its bytes.

    Stored files and platform artifacts are tenant data: they resolve only for
    ``tenant_id`` (artifacts through the API as that tenant) and never without one.
    """
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict) and isinstance(value.get("relkey"), str):
        return await _load_stored(value, tenant_id)
    if isinstance(value, dict) and "content_b64" in value:
        filename = str(value.get("filename") or "document")
        try:
            raw = base64.b64decode(str(value["content_b64"]), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise StepError(f"document '{filename}': invalid base64 ({exc})") from exc
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return Document(filename, raw, mime)
    if not is_document_ref(value):
        raise StepError(
            "a document must be a stored file {relkey, ...}, {filename, content_b64}, "
            f"a data: URI, an {ARTIFACT_PREFIX}<id> path or an http(s) URL"
        )
    ref = str(value).strip()
    if ref.startswith("data:"):
        match = _DATA_URI.match(ref)
        if not match:
            raise StepError("a data: URI document must be base64-encoded")
        mime = match.group(1) or "application/octet-stream"
        try:
            raw = base64.b64decode(match.group(2), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise StepError(f"data: URI document has invalid base64 ({exc})") from exc
        return Document(_filename_for("document", mime), raw, mime)
    if ref.startswith(ARTIFACT_PREFIX):
        if not tenant_id:
            raise StepError(f"{ref}: platform artifacts are only readable by a tenant's run")
        if not _ARTIFACT_PATH.fullmatch(ref):
            raise StepError(f"{ref} is not a platform artifact path ({ARTIFACT_PREFIX}<id>)")
        async with platform() as client:
            response = await client.get(ref)
        if response.status_code >= 400:
            raise StepError(f"could not fetch document {ref} (HTTP {response.status_code})")
        mime = response.headers.get("content-type", "application/octet-stream").split(";")[0]
        name = _disposition_filename(response) or unquote(urlparse(ref).path)
        return Document(_filename_for(name, mime), response.content, mime)
    return await _fetch_url(ref, fetch)


async def _fetch_url(ref: str, fetch: ClientFactory) -> Document:
    """Download a document URL under the egress policy and the upload limits."""
    from docie_bench.security import GENERIC_MIME_TYPES, detect_mime_type

    limit, allowed = _upload_limits()
    response = await _outbound(
        fetch, "GET", ref, label="document", deadline=FETCH_DEADLINE_SECONDS, limit=limit
    )
    if response.status_code >= 400:
        raise StepError(f"could not fetch document {ref} (HTTP {response.status_code})")
    name = _disposition_filename(response) or unquote(urlparse(ref).path)
    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime in GENERIC_MIME_TYPES:
        mime = (
            detect_mime_type(response.content)
            or mimetypes.guess_type(name)[0]
            or "application/octet-stream"
        )
    if mime not in allowed:
        raise StepError(
            f"document {ref} has content type {mime}, which is not an accepted upload type "
            f"({', '.join(sorted(allowed))})"
        )
    return Document(_filename_for(name, mime), response.content, mime)


# ------------------------------------------------------------------ shaping


def _chunk_params(strategy: str, size: Any, overlap: Any) -> dict[str, Any]:
    """Catalog ``size`` / ``overlap`` (tokens) as the strategy's own param names."""
    params: dict[str, Any] = {"unit": "tokens"}
    if strategy == "fixed":
        if size is not None:
            params["size"] = int(size)
        if overlap is not None:
            params["overlap"] = int(overlap)
    elif strategy == "sentence":
        if size is not None:
            params["target_size"] = int(size)
    elif strategy in ("markdown", "hierarchical", "semantic"):
        if size is not None:
            params["max_size"] = int(size)
        if strategy == "hierarchical" and overlap is not None:
            params["overlap"] = int(overlap)
    return params


def _chunk_source(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        pages = value.get("pages")
        if isinstance(pages, list) and pages and all(isinstance(p, dict) for p in pages):
            return {
                "pages": [
                    {"page": p.get("page"), "text": p.get("text"), "markdown": p.get("markdown")}
                    for p in pages
                ]
            }
        if isinstance(value.get("markdown"), str) and value["markdown"]:
            return {"markdown": value["markdown"]}
    return {"text": text_of(value)}


def _page_chunks(value: Any) -> dict[str, Any]:
    """The catalog's ``page`` strategy: one chunk per parsed page."""
    pages = value.get("pages") if isinstance(value, dict) else None
    if not isinstance(pages, list) or not pages:
        pages = [{"page": 1, "text": text_of(value)}]
    chunks = []
    for i, page in enumerate(pages):
        body = text_of(page)
        if body.strip():
            number = page.get("page") if isinstance(page, dict) else None
            chunks.append({"id": f"chunk-{i + 1:04d}", "text": body, "page": number or i + 1})
    return {"chunks": chunks, "count": len(chunks), "stats": {"strategy": "page"}}


def _embed_source(value: Any) -> dict[str, Any] | None:
    """``chunks`` / ``texts`` for the embed request, or None when ``value`` is a document."""
    if is_document_ref(value):
        return None
    if isinstance(value, dict) and isinstance(value.get("chunks"), list):
        value = value["chunks"]
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        chunks = []
        for c in value:
            if not isinstance(c.get("text"), str):
                raise StepError("embed: every chunk needs a 'text'")
            chunks.append({k: c[k] for k in ("text", "id", "page") if c.get(k) is not None})
        return {"chunks": chunks}
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return {"texts": value}
    if isinstance(value, dict) and isinstance(value.get("pages"), list):
        texts = [t for t in (text_of(p) for p in value["pages"]) if t.strip()]
        if texts:
            return {"texts": texts}
    text = text_of(value)
    if not text.strip():
        raise StepError("embed: nothing to embed in 'input'")
    return {"texts": [text]}


def _dynamic_schema(schema: str) -> dict[str, Any] | None:
    """A ``schema`` param holding a JSON object is a dynamic schema; else it names one."""
    if not schema.lstrip().startswith("{"):
        return None
    try:
        parsed = json.loads(schema)
    except ValueError as exc:
        raise StepError(f"extract: 'schema' looks like JSON but does not parse ({exc})") from exc
    if not isinstance(parsed, dict):
        raise StepError("extract: a JSON 'schema' must be an object")
    return parsed


def _saved_schema(schema: str) -> dict[str, Any] | None:
    """The spec of a schema saved in the builder, when ``schema`` names one
    that is not built in. Blocking (DB)."""
    from docie_bench.schemas.extraction import SCHEMA_REGISTRY

    if schema in SCHEMA_REGISTRY:
        return None
    from docie_bench.studio.dynamic_schemas import get_dynamic_schema

    saved = get_dynamic_schema(schema)
    spec = saved.get("spec") if saved else None
    return spec if isinstance(spec, dict) else None


def _with_text(completion: Any) -> Any:
    """Expose ``choices[0].message.content`` as ``text`` for later templates."""
    if isinstance(completion, dict):
        try:
            text = completion["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return completion
        return {**completion, "text": text}
    return completion


def _chat_body(model: str, content: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": text_of(content)}],
        "stream": False,
    }


def build_runners(
    client_factory: ClientFactory | None = None,
    webhook_client_factory: ClientFactory | None = None,
    *,
    tenant_id: str | None = None,
) -> Runners:
    """Runners for every step kind, calling the platform as ``tenant_id``.
    ``webhook_client_factory`` serves ``http`` steps and document URL downloads."""
    if client_factory is None:
        client_factory = lambda: platform_client(tenant_id)  # noqa: E731
    fetch = webhook_client_factory or _default_fetch_client

    async def post_json(path: str, body: dict[str, Any], label: str) -> dict[str, Any]:
        async with client_factory() as client:
            response = await client.post(path, json=body)
        return _dict(_check(response, f"{label} ({path})"), label)

    async def parse_backend(strategy: str) -> str | None:
        wanted = strategy.strip().lower() or "auto"
        if wanted == "auto":
            return None
        candidates = _PARSE_BACKENDS.get(wanted)
        if candidates is None:
            return wanted  # a backend id, passed through
        try:
            async with client_factory() as client:
                response = await client.get(PARSE_STRATEGIES_ROUTE)
            listed = response.json() if response.status_code == 200 else []
        except (httpx.HTTPError, ValueError):
            listed = []
        if not isinstance(listed, list) or not listed:
            return candidates[0]
        available = {s.get("id") for s in listed if isinstance(s, dict) and s.get("available")}
        for name in candidates:
            if name in available:
                return name
        raise StepError(
            f"parse strategy '{wanted}' has no available backend here "
            f"(needs one of: {', '.join(candidates)})"
        )

    async def parse(params: dict[str, Any]) -> Any:
        document = params.get("document")
        if document in (None, ""):
            raise StepError("parse step needs a 'document'")
        doc = await load_document(document, client_factory, fetch, tenant_id=tenant_id)
        form: dict[str, str] = {}
        backend = await parse_backend(str(params.get("strategy") or "auto"))
        if backend:
            form["strategy"] = backend
        async with client_factory() as client:
            response = await client.post(
                PARSE_ROUTE,
                files={"file": (doc.filename, doc.content, doc.content_type)},
                data=form,
            )
        body = _dict(_check(response, f"parse ({PARSE_ROUTE})"), "parse")
        pages = body.get("pages") or []
        if not body.get("text"):
            body["text"] = "\n\n".join(str(p["text"]) for p in pages if p.get("text"))
        if not body.get("markdown"):
            body["markdown"] = _join_pages(pages)
        body["filename"] = doc.filename
        return body

    async def chunk(params: dict[str, Any]) -> Any:
        strategy = str(params.get("strategy") or "markdown")
        value = params.get("input")
        if strategy == "page":
            return _page_chunks(value)
        body = {
            **_chunk_source(value),
            "strategy": strategy,
            "params": _chunk_params(strategy, params.get("size"), params.get("overlap")),
        }
        result = await post_json(CHUNK_ROUTE, body, "chunk")
        chunks = result.get("chunks") or []
        return {"chunks": chunks, "count": len(chunks), "stats": result.get("stats")}

    async def embed(params: dict[str, Any]) -> Any:
        model = str(params.get("model") or "").strip()
        if not model:
            raise StepError("embed step needs a 'model' (an embedding deployment)")
        value = params.get("input")
        source = _embed_source(value)
        if source is None:
            doc = await load_document(value, client_factory, fetch, tenant_id=tenant_id)
            encoded = base64.b64encode(doc.content).decode("ascii")
            source = {"file": {"filename": doc.filename, "content_b64": encoded}}
        result = await post_json(EMBED_ROUTE, {"model": model, **source}, "embed")
        return {**result, "count": len(result.get("items") or [])}

    async def extract(params: dict[str, Any]) -> Any:
        schema = str(params.get("schema") or "").strip()
        model = str(params.get("model") or "").strip()
        if not schema or not model:
            raise StepError("extract step needs a 'schema' and a 'model'")
        value = params.get("input")
        dynamic = _dynamic_schema(schema)
        if dynamic is None and not schema.lstrip().startswith("{"):
            dynamic = await asyncio.to_thread(_saved_schema, schema)
        if is_document_ref(value):
            if dynamic is not None:
                raise StepError("extract: a custom schema needs parsed text, not a file")
            doc = await load_document(value, client_factory, fetch, tenant_id=tenant_id)
            async with client_factory() as client:
                response = await client.post(
                    EXTRACT_FILE_ROUTE,
                    files={"file": (doc.filename, doc.content, doc.content_type)},
                    data={"schema_name": schema, "model_profile": model},
                )
            result = _dict(_check(response, f"extract ({EXTRACT_FILE_ROUTE})"), "extract")
        else:
            text = text_of(value)
            if not text.strip():
                raise StepError("extract: 'input' has no text")
            body: dict[str, Any] = {"text": text, "schema_name": schema, "model_profile": model}
            if dynamic is not None:
                body.update(schema_name="dynamic", schema_mode="dynamic", dynamic_schema=dynamic)
            result = await post_json(EXTRACT_TEXT_ROUTE, body, "extract")
        return {
            "data": result.get("result"),
            "schema_name": result.get("schema_name"),
            "model_profile": result.get("model_profile"),
            "validation": result.get("validation"),
            "request_id": result.get("request_id"),
            "latency_ms": result.get("latency_ms"),
        }

    async def pii_detect(params: dict[str, Any]) -> Any:
        body: dict[str, Any] = {"text": text_of(params.get("input"))}
        if params.get("entity_types"):
            body["entity_types"] = list(params["entity_types"])
        result = await post_json(PII_ROUTE, body, "pii_detect")
        first = (result.get("results") or [{}])[0]
        return {
            "spans": first.get("spans") or [],
            "counts": result.get("counts") or {},
            "analyzers": result.get("analyzers"),
        }

    async def anonymize(params: dict[str, Any]) -> Any:
        value = params.get("input")
        structured = _structured(value)
        text = (
            json.dumps(structured, ensure_ascii=False, default=str)
            if structured is not None
            else text_of(value)
        )
        operator = str(params.get("operators") or "replace")
        body = {
            "text": text,
            "default_operator": {"op": _ANONYMIZE_OPS.get(operator, operator)},
            "reversible": bool(params.get("reversible", False)),
        }
        result = await post_json(ANONYMIZE_ROUTE, body, "anonymize")
        output: dict[str, Any] = {
            "text": result.get("text"),
            "items": result.get("items") or [],
            "vault_token": result.get("vault_token"),
            "expires_at": result.get("expires_at"),
        }
        if structured is not None:
            with contextlib.suppress(ValueError):
                output["data"] = json.loads(str(result.get("text")))
        return output

    async def guardrails(params: dict[str, Any]) -> Any:
        body: dict[str, Any] = {"text": text_of(params.get("input"))}
        if params.get("checks"):
            body["checks"] = list(params["checks"])
        result = await post_json(GUARDRAILS_ROUTE, body, "guardrails")
        if result.get("verdict") == "block":
            blocked = [
                f"{c.get('check')}: {'; '.join(c.get('reasons') or [])}"
                for c in result.get("checks") or []
                if isinstance(c, dict) and c.get("verdict") == "block"
            ]
            raise StepError("guardrails blocked the input -- " + " | ".join(blocked))
        return result

    async def chat(params: dict[str, Any]) -> Any:
        model = str(params.get("model") or "").strip()
        if not model:
            raise StepError("chat step needs a 'model' (a deployment or profile name)")
        async with client_factory() as client:
            response = await client.post(CHAT_ROUTE, json=_chat_body(model, params.get("prompt")))
        return _with_text(_check(response, "chat"))

    async def transcribe(params: dict[str, Any]) -> Any:
        model = str(params.get("model") or "").strip()
        if not model:
            raise StepError("transcribe step needs a 'model' (a speech-to-text deployment)")
        audio = params.get("audio")
        if audio in (None, ""):
            raise StepError("transcribe step needs an 'audio' file")
        doc = _audio_named(await load_document(audio, client_factory, fetch, tenant_id=tenant_id))
        language = str(params.get("language") or "auto").strip().lower()
        form = {"model": model}
        if language != "auto":
            form["language"] = language
        for _ in range(TRANSCRIBE_LOAD_RETRIES):
            async with client_factory() as client:
                response = await client.post(
                    TRANSCRIBE_ROUTE,
                    files={"file": (doc.filename, doc.content, doc.content_type)},
                    data=form,
                )
            if response.status_code != 202:
                break
            eta = _json_or_text(response)
            wait = eta.get("eta_seconds") if isinstance(eta, dict) else None
            await asyncio.sleep(min(max(float(wait or 5), 2.0), 15.0))
        body = _dict(_check(response, f"transcribe ({TRANSCRIBE_ROUTE})"), "transcribe")
        return {
            "text": str(body.get("text") or ""),
            "language": language,
            "filename": doc.filename,
            "usage": body.get("usage") or {},
        }

    async def agent(params: dict[str, Any]) -> Any:
        name = str(params.get("name") or "").strip()
        if not name:
            raise StepError("agent step needs a 'name'")
        if _NOT_A_SEGMENT.search(name):
            raise StepError(f"agent step: {name!r} is not an agent name")
        path = f"/v1/agents/{name}/chat/completions"
        async with client_factory() as client:
            response = await client.post(path, json=_chat_body(name, params.get("input")))
        return _with_text(_check(response, f"agent '{name}'"))

    async def webhook(params: dict[str, Any]) -> Any:
        url = str(params.get("url") or "")
        if not url.startswith(("http://", "https://")):
            raise StepError("http step needs an absolute 'url' (http:// or https://)")
        method = str(params.get("method") or "POST").upper()
        if method not in _HTTP_METHODS:
            raise StepError(f"http step: unsupported method {method}")
        raw = params.get("body")
        kwargs: dict[str, Any] = {}
        if method != "GET" and raw not in (None, ""):
            if isinstance(raw, str):
                try:
                    kwargs["json"] = json.loads(raw)
                except ValueError:
                    kwargs["content"] = raw.encode("utf-8")
            else:
                kwargs["json"] = raw
        response = await _outbound(
            fetch,
            method,
            url,
            label="http step",
            deadline=HTTP_STEP_DEADLINE_SECONDS,
            limit=_upload_limits()[0],
            **kwargs,
        )
        if response.status_code >= 400:
            raise StepError(
                f"{method} {url} returned HTTP {response.status_code}: {_detail(response)}"
            )
        return {"status_code": response.status_code, "body": _json_or_text(response)}

    runners: dict[str, StepRunner] = {
        "parse": parse,
        "chunk": chunk,
        "embed": embed,
        "extract": extract,
        "pii_detect": pii_detect,
        "anonymize": anonymize,
        "guardrails": guardrails,
        "transcribe": transcribe,
        "chat": chat,
        "agent": agent,
        "http": webhook,
    }
    deliver = _deliver_runner(tenant_id)
    if deliver is not None:
        runners["deliver"] = deliver
    return runners


def _deliver_runner(tenant_id: str | None) -> StepRunner | None:
    """``deliver`` resolves connectors in the run's tenant only; without a tenant
    (or without ``connector_store``) the kind has no runner."""
    if not tenant_id:
        return None
    try:
        connector_store = importlib.import_module(
            "docie_bench.platform.workflows.connector_store"
        )
    except ImportError:
        return None
    runner: StepRunner = connector_store.deliver_step_runner(tenant_id, StepError)
    return runner
