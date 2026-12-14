"""Runs one batch file through a platform operation, over the platform's own HTTP API.

Calls go in-process (httpx ASGI transport against ``docie_bench.api.app``)
unless ``DOCIE_BATCH_API_BASE_URL`` points at a running API, and carry the
credential of whoever started the job, so tenant scoping, quotas and usage
attribution are the same as a direct call. An operation whose route is not
mounted on this platform fails its files with "operation not available".
"""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import logging
import os
import random
import time
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

import httpx

from docie_bench.platform.documents import batch_store

logger = logging.getLogger("docie_bench.platform.documents.batch")

TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json"}
_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
MAX_ATTEMPTS = int(os.getenv("DOCIE_DOCUMENT_BATCH_MAX_ATTEMPTS", "3"))
MAX_LOADING_WAIT = 120.0


def batch_concurrency() -> int:
    return max(1, min(16, int(os.getenv("DOCIE_DOCUMENT_BATCH_CONCURRENCY", "4"))))


class OperationUnavailableError(Exception):
    """The operation's route is not mounted here; retrying cannot help."""


class OperationFailedError(Exception):
    """The operation rejected this file (4xx); retrying cannot help."""


class TransientError(Exception):
    """Rate limit, server error or timeout: worth another attempt."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class OpOutput:
    result: Any
    # Optional produced file (a redacted PDF): (name, bytes, media type).
    output: tuple[str, bytes, str] | None = None
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class OpContext:
    client: httpx.AsyncClient
    routes: set[str] | None
    filename: str
    content: bytes
    params: dict[str, Any]

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.filename).suffix.lower()

    def b64(self) -> str:
        return base64.b64encode(self.content).decode("ascii")

    def file_part(self) -> dict[str, tuple[str, bytes, str]]:
        return {"file": (self.filename, self.content, "application/octet-stream")}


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


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None


def _loading_eta(response: httpx.Response) -> float | None:
    """``eta_seconds`` of a 202 "model is starting" answer, capped."""
    try:
        detail = response.json().get("detail")
        eta = float(detail.get("eta_seconds"))
    except (ValueError, TypeError, AttributeError):
        return None
    return max(1.0, min(eta, MAX_LOADING_WAIT))


async def _call(
    ctx: OpContext,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    form: dict[str, Any] | None = None,
    with_file: bool = False,
) -> Any:
    if ctx.routes is not None and path not in ctx.routes:
        raise OperationUnavailableError(f"operation not available on this platform ({path})")
    try:
        if json_body is not None:
            response = await ctx.client.post(path, json=json_body)
        else:
            data = {k: _form_value(v) for k, v in (form or {}).items() if v not in (None, "")}
            files = ctx.file_part() if with_file else None
            response = await ctx.client.post(path, data=data, files=files)
    except httpx.TimeoutException as exc:
        raise TransientError(f"{path} timed out") from exc
    except httpx.TransportError as exc:
        raise TransientError(f"{path} unreachable: {exc}") from exc
    status = response.status_code
    if ctx.routes is None and status in (404, 405) and not response.headers.get("X-Docie-Error"):
        raise OperationUnavailableError(f"operation not available on this platform ({path})")
    if status == 202:
        # A cold model was asked to load: nothing was computed yet.
        raise TransientError(
            f"{path}: model loading: {_detail(response)}",
            _retry_after(response) or _loading_eta(response),
        )
    if status == 429 or status >= 500:
        raise TransientError(f"{path}: HTTP {status}: {_detail(response)}", _retry_after(response))
    if status >= 400:
        raise OperationFailedError(f"HTTP {status}: {_detail(response)}")
    try:
        return response.json()
    except ValueError:
        return response.text


def _form_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def _pick(params: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: params[k] for k in keys if params.get(k) not in (None, "", [])}


async def document_text(ctx: OpContext) -> str:
    """Plain text of the file: decoded directly, or via the parse operation."""
    if ctx.suffix in TEXT_SUFFIXES:
        return ctx.content.decode("utf-8", errors="replace")
    form = {"formats": "text", **_pick(ctx.params, ("parse_strategy", "language"))}
    if "parse_strategy" in form:
        form["strategy"] = form.pop("parse_strategy")
    try:
        parsed = await _call(ctx, "/v1/documents/parse", form=form, with_file=True)
    except OperationUnavailableError as exc:
        raise OperationUnavailableError(
            "operation not available: reading text out of this file type needs "
            "the parse operation (/v1/documents/parse)"
        ) from exc
    text = parsed.get("text") if isinstance(parsed, dict) else None
    if not text and isinstance(parsed, dict):
        text = "\n\n".join(str(p.get("text") or "") for p in parsed.get("pages") or [])
    if not (text or "").strip():
        raise OperationFailedError("no text found in the document")
    return str(text)


async def _parse(ctx: OpContext) -> OpOutput:
    form = _pick(ctx.params, ("strategy", "pages", "language", "formats"))
    result = await _call(ctx, "/v1/documents/parse", form=form, with_file=True)
    pages = result.get("page_count") if isinstance(result, dict) else None
    return OpOutput(result, summary={"pages": pages})


async def _classify(ctx: OpContext) -> OpOutput:
    body: dict[str, Any] = _pick(
        ctx.params, ("labels", "backend", "model", "multi_label", "per_page")
    )
    if ctx.suffix in TEXT_SUFFIXES:
        body["text"] = ctx.content.decode("utf-8", errors="replace")
    else:
        body.update(content_b64=ctx.b64(), filename=ctx.filename)
    result = await _call(ctx, "/v1/documents/classify", json_body=body)
    top = result.get("top") if isinstance(result, dict) else None
    return OpOutput(result, summary={"label": top})


async def _tables(ctx: OpContext) -> OpOutput:
    form = _pick(
        ctx.params,
        ("strategy", "pages", "ocr_backend", "model", "merge_pages", "normalize_numbers"),
    )
    form["format"] = "json"
    result = await _call(ctx, "/v1/documents/tables", form=form, with_file=True)
    tables = result.get("tables") if isinstance(result, dict) else None
    return OpOutput(result, summary={"tables": len(tables) if isinstance(tables, list) else None})


async def _extract(ctx: OpContext) -> OpOutput:
    selectors = _pick(ctx.params, ("model_profile", "routing_policy", "language"))
    if ctx.params.get("dynamic_schema"):
        body = {
            "text": await document_text(ctx),
            "schema_mode": "dynamic",
            "dynamic_schema": ctx.params["dynamic_schema"],
            **selectors,
        }
        result = await _call(ctx, "/v1/extract/text", json_body=body)
    elif ctx.suffix in TEXT_SUFFIXES:
        body = {
            "text": ctx.content.decode("utf-8", errors="replace"),
            "schema_name": ctx.params.get("schema_name") or "invoice",
            **selectors,
        }
        result = await _call(ctx, "/v1/extract/text", json_body=body)
    else:
        form = {
            "schema_name": ctx.params.get("schema_name") or "invoice",
            **selectors,
            **_pick(ctx.params, ("ocr_backend",)),
        }
        result = await _call(ctx, "/v1/extract/file", form=form, with_file=True)
    fields = result.get("data") if isinstance(result, dict) else None
    return OpOutput(result, summary={"fields": len(fields) if isinstance(fields, dict) else None})


async def _pii(ctx: OpContext) -> OpOutput:
    body = {
        "text": await document_text(ctx),
        **_pick(ctx.params, ("entity_types", "analyzers", "model", "min_score")),
    }
    result = await _call(ctx, "/v1/security/pii/detect", json_body=body)
    counts = result.get("counts") if isinstance(result, dict) else None
    found = sum(counts.values()) if isinstance(counts, dict) else None
    return OpOutput(result, summary={"entities": found})


async def _anonymize(ctx: OpContext) -> OpOutput:
    body = {
        "text": await document_text(ctx),
        **_pick(ctx.params, ("entity_types", "operators", "default_operator")),
    }
    result = await _call(ctx, "/v1/security/anonymize", json_body=body)
    output = None
    if isinstance(result, dict) and isinstance(result.get("text"), str):
        stem = PurePosixPath(ctx.filename).stem
        output = (f"{stem}.anonymized.txt", result["text"].encode("utf-8"), "text/plain")
    items = result.get("items") if isinstance(result, dict) else None
    return OpOutput(
        result, output, summary={"replaced": len(items) if isinstance(items, list) else None}
    )


async def _redact(ctx: OpContext) -> OpOutput:
    if ctx.suffix != ".pdf":
        raise OperationFailedError("redaction works on PDF files only")
    body = {
        "content_b64": ctx.b64(),
        "filename": ctx.filename,
        "mode": "burn",
        **_pick(ctx.params, ("entity_types", "analyzers", "guard_model", "terms", "ocr")),
    }
    result = await _call(ctx, "/v1/security/redact/pdf", json_body=body)
    output = None
    if isinstance(result, dict) and result.get("pdf_b64"):
        pdf = base64.b64decode(str(result.pop("pdf_b64")))
        stem = PurePosixPath(ctx.filename).stem
        output = (f"{stem}.redacted.pdf", pdf, "application/pdf")
    report = result.get("report") if isinstance(result, dict) else None
    boxes = report.get("total") if isinstance(report, dict) else None
    return OpOutput(result, output, summary={"boxes": boxes})


async def _summarize(ctx: OpContext) -> OpOutput:
    form = _pick(ctx.params, ("model", "style", "length", "language"))
    result = await _call(ctx, "/v1/documents/summarize", form=form, with_file=True)
    return OpOutput(result)


@dataclass(frozen=True)
class Operation:
    id: str
    label: str
    run: Callable[[OpContext], Awaitable[OpOutput]]
    routes: tuple[str, ...]
    required: tuple[str, ...] = ()
    pdf_only: bool = False


OPERATIONS: dict[str, Operation] = {
    op.id: op
    for op in (
        Operation("parse", "Parse", _parse, ("/v1/documents/parse",)),
        Operation("classify", "Classify", _classify, ("/v1/documents/classify",)),
        Operation("tables", "Extract tables", _tables, ("/v1/documents/tables",)),
        Operation(
            "extract",
            "Extract with a schema",
            _extract,
            ("/v1/extract/file", "/v1/extract/text"),
        ),
        Operation("pii", "Detect PII", _pii, ("/v1/security/pii/detect",)),
        Operation("anonymize", "Anonymize", _anonymize, ("/v1/security/anonymize",)),
        Operation("redact", "Redact PDFs", _redact, ("/v1/security/redact/pdf",), pdf_only=True),
        Operation(
            "summarize", "Summarize", _summarize, ("/v1/documents/summarize",), required=("model",)
        ),
    )
}


def validate_params(operation: str, params: dict[str, Any]) -> str | None:
    """A reason the job cannot start, or None."""
    op = OPERATIONS.get(operation)
    if op is None:
        return f"unknown operation {operation!r}; expected one of {', '.join(OPERATIONS)}"
    missing = [k for k in op.required if not params.get(k)]
    if missing:
        return f"{op.label} needs {', '.join(missing)}"
    analyzers = params.get("analyzers") or []
    model_key = "guard_model" if operation == "redact" else "model"
    if "model" in analyzers and not params.get(model_key):
        return f"the 'model' analyzer needs '{model_key}' (a deployed encoder)"
    if operation == "extract":
        if params.get("model_profile") and params.get("routing_policy"):
            return "'model_profile' and 'routing_policy' are mutually exclusive"
        if params.get("dynamic_schema") is not None and not isinstance(
            params["dynamic_schema"], dict
        ):
            return "'dynamic_schema' must be a JSON object"
    return None


def available_routes() -> set[str] | None:
    """POST paths mounted on the in-process app, or None when calling a remote API."""
    if os.getenv("DOCIE_BATCH_API_BASE_URL", "").strip():
        return None
    from docie_bench.api import app

    return {
        str(getattr(route, "path", ""))
        for route in app.routes
        if "POST" in (getattr(route, "methods", None) or set())
    }


def operation_availability(routes: set[str] | None) -> dict[str, bool]:
    if routes is None:
        return dict.fromkeys(OPERATIONS, True)
    return {op.id: any(r in routes for r in op.routes) for op in OPERATIONS.values()}


# ---- credentials ---------------------------------------------------------


def credential_for(tenant: Any) -> dict[str, Any]:
    """A reference to the caller's identity; no secret is ever stored."""
    if getattr(tenant, "studio_user", False):
        return {"kind": "session", "login": tenant.tenant_id}
    if getattr(tenant, "api_key_id", None):
        return {"kind": "issued", "api_key_id": tenant.api_key_id}
    if getattr(tenant, "operator", False):
        return {"kind": "operator", "tenant_id": tenant.tenant_id}
    # Anonymous tenants are keyed by client address ("anon:<ip>").
    return {"kind": "anonymous", "tenant_id": getattr(tenant, "tenant_id", None)}


_revealed: dict[str, tuple[float, str]] = {}
_REVEAL_TTL = 600.0


def resolve_credential(credential: dict[str, Any]) -> str | None:
    """The X-API-Key to call the operations with, or None for anonymous.

    Raises OperationFailedError when the identity that started the job can no
    longer be resolved (revoked key, removed operator key).
    """
    kind = credential.get("kind")
    if kind == "session":
        from docie_bench import studio_session

        try:
            return studio_session.mint(str(credential["login"]), ttl_seconds=900)
        except Exception as exc:  # noqa: BLE001 - signing secret missing
            raise OperationFailedError(f"cannot act as the job's user: {exc}") from exc
    if kind == "issued":
        key_id = str(credential.get("api_key_id"))
        cached = _revealed.get(key_id)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        from docie_bench.studio.api_key_store import reveal_key

        try:
            secret = reveal_key(key_id)
        except Exception as exc:  # noqa: BLE001 - encryption key missing
            raise OperationFailedError(f"cannot use the job's API key: {exc}") from exc
        if secret is None:
            raise OperationFailedError("the API key that started this job no longer exists")
        _revealed[key_id] = (time.monotonic() + _REVEAL_TTL, secret)
        return secret
    if kind == "operator":
        from docie_bench.security import parse_api_keys
        from docie_bench.settings import get_settings

        keys = parse_api_keys(get_settings().api_keys.get_secret_value())
        for key, tenant_id in keys.items():
            if tenant_id == credential.get("tenant_id"):
                return key
        raise OperationFailedError("the operator key that started this job is no longer configured")
    return None


ClientFactory = Callable[[str | None], httpx.AsyncClient]


def platform_client(api_key: str | None, client_host: str | None = None) -> httpx.AsyncClient:
    headers = {"x-api-key": api_key} if api_key else {}
    base_url = os.getenv("DOCIE_BATCH_API_BASE_URL", "").strip()
    if base_url:
        return httpx.AsyncClient(base_url=base_url, headers=headers, timeout=_TIMEOUT)
    from docie_bench.api import app

    # In-process, the request's client address is ours to set: an anonymous
    # job's calls keep its owner's address, so quota and usage stay theirs.
    client = (client_host, 0) if client_host else ("127.0.0.1", 123)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False, client=client),
        base_url="http://platform.internal",
        headers=headers,
        timeout=_TIMEOUT,
    )


def client_for(credential: dict[str, Any], api_key: str | None) -> httpx.AsyncClient:
    tenant_id = str(credential.get("tenant_id") or "")
    anonymous = credential.get("kind") == "anonymous" and tenant_id.startswith("anon:")
    return platform_client(api_key, tenant_id[len("anon:") :] if anonymous else None)


# ---- inputs and results --------------------------------------------------


def _blobs() -> Any:
    from docie_bench.studio.store import default_blob_store

    return default_blob_store()


def read_input(item: dict[str, Any]) -> bytes:
    if item.get("input_relkey"):
        return bytes(_blobs().read(str(item["input_relkey"])))
    source_key = item.get("source_key")
    if source_key:
        from docie_bench.platform.documents.batch_sources import fetch_object

        return fetch_object(str(item.get("source") or ""), str(source_key))
    raise OperationFailedError("the file's content is missing")


# ---- one file --------------------------------------------------------------


@dataclass
class Runtime:
    """Seams for tests; ``None`` means the module default, looked up at call time."""

    client_factory: ClientFactory | None = None
    routes: Callable[[], set[str] | None] | None = None
    sleep: Callable[[float], Awaitable[None]] | None = None


async def _attempt(job_id: str, item: dict[str, Any], runtime: Runtime) -> OpOutput:
    op = OPERATIONS.get(str(item["operation"]))
    if op is None:
        raise OperationFailedError(f"unknown operation {item['operation']!r}")
    content = await asyncio.to_thread(read_input, item)
    credential = await asyncio.to_thread(batch_store.job_credential, job_id)
    api_key = await asyncio.to_thread(resolve_credential, credential)
    routes = (runtime.routes or available_routes)()
    if runtime.client_factory is not None:
        client = runtime.client_factory(api_key)
    else:
        client = client_for(credential, api_key)
    async with client:
        ctx = OpContext(
            client=client,
            routes=routes,
            filename=str(item["filename"]),
            content=content,
            params=dict(item.get("params") or {}),
        )
        return await op.run(ctx)


def _store_output(item: dict[str, Any], out: OpOutput) -> dict[str, Any]:
    blobs = _blobs()
    payload = json.dumps(out.result, ensure_ascii=False, default=str).encode("utf-8")
    stem = PurePosixPath(str(item["filename"])).name
    result = blobs.put(name=f"{stem}.json", content=payload, media_type="application/json")
    stored: dict[str, Any] = {"result_relkey": result.relkey}
    if out.output is not None:
        name, data, media = out.output
        produced = blobs.put(name=name, content=data, media_type=media)
        stored.update(output_relkey=produced.relkey, output_name=name)
    summary = {k: v for k, v in out.summary.items() if v is not None}
    stored["summary"] = summary or None
    return stored


async def process_item(
    job_id: str, position: int, runtime: Runtime | None = None
) -> dict[str, Any]:
    """Run one file to a settled state, retrying transient errors in place.

    Never raises: a file's failure is recorded on its row and the job goes on.
    """
    runtime = runtime or Runtime()
    while True:
        item = await asyncio.to_thread(batch_store.start_item, job_id, position)
        if item is None:
            return {"position": position, "status": "skipped"}
        started = time.perf_counter()
        error: str | None = None
        try:
            out = await _attempt(job_id, item, runtime)
            stored = await asyncio.to_thread(_store_output, item, out)
        except TransientError as exc:
            if int(item["attempts"]) < MAX_ATTEMPTS:
                delay = exc.retry_after or min(30.0, 2.0 ** int(item["attempts"]))
                await asyncio.to_thread(
                    batch_store.finish_item, job_id, position, status="pending", error=str(exc)
                )
                jitter = random.uniform(0, 0.5)  # noqa: S311 - backoff jitter, not crypto
                await (runtime.sleep or asyncio.sleep)(delay + jitter)
                continue
            attempts = item["attempts"]
            status, error, stored = "failed", f"{exc} (gave up after {attempts} attempts)", {}
        except (OperationUnavailableError, OperationFailedError) as exc:
            status, error, stored = "failed", str(exc), {}
        except Exception as exc:  # noqa: BLE001 - one bad file never stops the job
            logger.warning("batch %s file %s failed", job_id, position, exc_info=True)
            status, error, stored = "failed", f"{type(exc).__name__}: {exc}", {}
        else:
            status, error = "done", None
        latency = int((time.perf_counter() - started) * 1000)
        await asyncio.to_thread(
            batch_store.finish_item,
            job_id,
            position,
            status=status,
            error=error,
            latency_ms=latency,
            **stored,
        )
        return {"position": position, "status": status}


async def run_job(job_id: str, runtime: Runtime | None = None) -> dict[str, Any] | None:
    """In-process path: every pending file, ``batch_concurrency()`` at a time."""
    try:
        await asyncio.to_thread(batch_store.mark_job_running, job_id)
        positions = await asyncio.to_thread(batch_store.pending_positions, job_id)
        gate = asyncio.Semaphore(batch_concurrency())

        async def one(position: int) -> None:
            async with gate:
                await process_item(job_id, position, runtime)

        await asyncio.gather(*(one(p) for p in positions))
    except Exception as exc:  # noqa: BLE001 - whole-job failure is recorded, not lost
        logger.exception("batch %s failed", job_id)
        await asyncio.to_thread(batch_store.fail_job, job_id, str(exc))
    return await asyncio.to_thread(batch_store.settle_job, job_id)


# ---- exports -----------------------------------------------------------------


def _read_json(relkey: str | None) -> Any:
    if not relkey:
        return None
    try:
        return json.loads(_blobs().read(relkey))
    except (OSError, ValueError):
        return None


def _flatten(value: Any, prefix: str = "", out: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, inner in value.items():
            _flatten(inner, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(value, list):
        out[prefix] = json.dumps(value, ensure_ascii=False, default=str)
    else:
        out[prefix] = value
    return out


def _rows(job_id: str) -> list[dict[str, Any]]:
    items, _ = batch_store.list_items(job_id)
    return [
        {
            "position": i["position"],
            "filename": i["filename"],
            "status": i["status"],
            "attempts": i["attempts"],
            "error": i["error"],
            "latency_ms": i["latency_ms"],
            "output_name": i["output_name"],
            "output_ref": i["output_ref"],
            "result": _read_json(i["result_ref"]) if i["status"] == "done" else None,
        }
        for i in items
    ]


def export_jsonl(job_id: str) -> bytes:
    lines = []
    for row in _rows(job_id):
        row.pop("output_ref")
        lines.append(json.dumps(row, ensure_ascii=False, default=str))
    return ("\n".join(lines) + "\n").encode("utf-8") if lines else b""


_CSV_BASE = ["position", "filename", "status", "attempts", "error", "latency_ms"]
_CSV_MAX_COLUMNS = 200


def export_csv(job_id: str) -> bytes:
    rows = _rows(job_id)
    flat = [_flatten(r["result"]) if isinstance(r["result"], dict) else {} for r in rows]
    columns: list[str] = []
    for record in flat:
        for key in record:
            if key not in columns and len(columns) < _CSV_MAX_COLUMNS:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(_CSV_BASE + [f"result.{c}" for c in columns])
    for row, record in zip(rows, flat, strict=True):
        writer.writerow([row[c] for c in _CSV_BASE] + [record.get(c) for c in columns])
    return buffer.getvalue().encode("utf-8")


def export_zip(job_id: str) -> bytes:
    rows = _rows(job_id)
    blobs = _blobs()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("results.jsonl", export_jsonl(job_id))
        archive.writestr("results.csv", export_csv(job_id))
        for row in rows:
            prefix = f"{row['position']:04d}-{PurePosixPath(row['filename']).name}"
            if row["result"] is not None:
                archive.writestr(
                    f"results/{prefix}.json",
                    json.dumps(row["result"], ensure_ascii=False, indent=2, default=str),
                )
            if row["output_ref"] and row["output_name"]:
                try:
                    data = blobs.read(str(row["output_ref"]))
                except (OSError, ValueError):
                    continue
                archive.writestr(f"outputs/{row['position']:04d}-{row['output_name']}", data)
    return buffer.getvalue()
