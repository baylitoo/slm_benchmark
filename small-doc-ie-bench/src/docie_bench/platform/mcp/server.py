"""ADBI platform MCP server: platform capabilities as agent tools.

Every tool is a thin proxy over one platform route; nothing runs locally.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import mimetypes
import time
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.applications import Starlette
from starlette.types import ASGIApp, Receive, Scope, Send

from docie_bench.platform.mcp.client import (
    PlatformClient,
    PlatformConfig,
    PlatformError,
    caller_api_key,
)

SERVER_NAME = "adbi-platform"
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_EMBED_TEXTS = 256
MAX_WAIT_SECONDS = 120
POLL_SECONDS = 2.0
_TERMINAL_RUN_STATES = {"succeeded", "failed", "cancelled"}
_request_api_key: ContextVar[str | None] = ContextVar("adbi_mcp_api_key", default=None)
GuardrailCheck = Literal["prompt_injection", "jailbreak", "secrets", "pii_leak", "topic_denylist"]

INSTRUCTIONS = """\
Tools for the ADBI AI Platform: small models running on the organisation's own servers.
Prefer them over doing the work yourself when the task is document parsing, structured
extraction, personal-data detection or masking, prompt-safety checks, search over indexed
document collections, or a saved workflow. Call list_capabilities first if unsure what
this platform has deployed. Documents go in as base64 (content_base64 + filename) or,
for a local stdio server, as a file_path.
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
COMPUTE = ToolAnnotations(
    read_only_hint=True, idempotent_hint=True, open_world_hint=False
)
SIDE_EFFECT = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, open_world_hint=False
)

TOOL_ROUTES = {
    "extract_document": "/v1/extract/text",
    "parse_document": "/v1/documents/parse",
    "detect_pii": "/v1/security/pii/detect",
    "anonymize_text": "/v1/security/anonymize",
    "deanonymize_text": "/v1/security/deanonymize",
    "check_prompt": "/v1/security/guardrails/check",
    "search_collection": "/v1/documents/collections/{name}/search",
    "ask_collection": "/v1/documents/collections/{name}/ask",
    "run_workflow": "/v1/workflows/{name}/runs",
    "get_run": "/v1/workflows/runs/{run_id}",
    "chat_small_model": "/v1/chat/completions",
    "embed_texts": "/v1/embeddings",
}

FilePath = Annotated[
    str | None,
    Field(description="Path to a PDF or image on the machine running this server (stdio only)."),
]
ContentB64 = Annotated[
    str | None, Field(description="The document bytes, base64-encoded. Use with filename.")
]
Filename = Annotated[
    str | None, Field(description="File name with extension (e.g. claim.pdf); sets the type.")
]


def build_server(
    *,
    config: PlatformConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    allow_local_files: bool = True,
) -> MCPServer:
    """Build the server. ``transport`` is a test seam for the outbound HTTP calls."""
    cfg = config or PlatformConfig.from_env()
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    def client(ctx: Context | None) -> PlatformClient:
        headers: Mapping[str, str] | None = None
        if ctx is not None:
            try:
                headers = ctx.headers
            except ValueError:
                headers = None
        key = caller_api_key(headers) or _request_api_key.get()
        return PlatformClient(cfg, api_key=key, transport=transport)

    async def call(
        ctx: Context | None, method: str, path: str, *, capability: str, **kw: Any
    ) -> Any:
        try:
            return await client(ctx).request(method, path, capability=capability, **kw)
        except PlatformError as exc:
            raise ToolError(str(exc)) from exc

    def upload(
        file_path: str | None, content_base64: str | None, filename: str | None
    ) -> tuple[str, bytes, str]:
        try:
            return read_document(file_path, content_base64, filename, allow_local_files)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=COMPUTE)
    async def extract_document(
        ctx: Context,
        text: Annotated[
            str | None, Field(description="Document text, when you already have it.")
        ] = None,
        file_path: FilePath = None,
        content_base64: ContentB64 = None,
        filename: Filename = None,
        schema_name: Annotated[
            str, Field(description="Built-in schema (e.g. invoice) the result follows.")
        ] = "invoice",
        dynamic_schema_name: Annotated[
            str | None,
            Field(description="A saved custom schema (resource adbi://schemas). Text input only."),
        ] = None,
        model_profile: Annotated[
            str | None, Field(description="Deployment or profile to use, e.g. nuextract3.")
        ] = None,
        language: Annotated[str | None, Field(description="Language hint, e.g. fr.")] = None,
    ) -> dict[str, Any]:
        """Extract structured fields (amounts, dates, parties, line items...) from one
        document into JSON that follows a schema. Give exactly one of text, file_path or
        content_base64+filename. Returns the result, its validation report and the model used."""
        has_file = bool(file_path or content_base64)
        if bool(text) == has_file:
            raise ToolError("Give exactly one of text, file_path or content_base64+filename.")
        if has_file:
            if dynamic_schema_name:
                raise ToolError(
                    "A saved custom schema needs text input: call parse_document first, then "
                    "extract_document with its markdown as text."
                )
            name, data, mime = upload(file_path, content_base64, filename)
            form = {"schema_name": schema_name}
            form.update(_present(model_profile=model_profile, language=language))
            result = await call(
                ctx,
                "POST",
                "/v1/extract/file",
                capability="Extraction",
                data=form,
                files={"file": (name, data, mime)},
            )
            return _as_dict(result)
        body: dict[str, Any] = {"text": text, "schema_name": schema_name}
        body.update(_present(model_profile=model_profile, language=language))
        if dynamic_schema_name:
            saved = await call(
                ctx,
                "GET",
                f"/v1/studio/schemas/dynamic/{_seg(dynamic_schema_name)}",
                capability="Custom schema lookup",
            )
            spec = saved.get("spec") if isinstance(saved, dict) else None
            if not isinstance(spec, dict):
                raise ToolError(f"Saved schema {dynamic_schema_name!r} has no usable spec.")
            body.update(schema_name=dynamic_schema_name, schema_mode="dynamic", dynamic_schema=spec)
        return _as_dict(
            await call(ctx, "POST", "/v1/extract/text", capability="Extraction", json=body)
        )

    @server.tool(annotations=COMPUTE)
    async def parse_document(
        ctx: Context,
        file_path: FilePath = None,
        content_base64: ContentB64 = None,
        filename: Filename = None,
        strategy: Annotated[
            str | None, Field(description="OCR/parse strategy; omit for the platform default.")
        ] = None,
        pages: Annotated[str | None, Field(description="Page range, e.g. 1-3,5.")] = None,
        language: Annotated[str | None, Field(description="OCR language hint, e.g. fr.")] = None,
        include_blocks: Annotated[
            bool, Field(description="Also return layout blocks with bounding boxes (verbose).")
        ] = False,
    ) -> dict[str, Any]:
        """Turn a PDF or image into clean markdown, page by page (OCR included). Use it to
        read a document, or before extract_document with a custom schema."""
        name, data, mime = upload(file_path, content_base64, filename)
        form = {"formats": "markdown,blocks" if include_blocks else "markdown"}
        form.update(_present(strategy=strategy, pages=pages, language=language))
        parsed = _as_dict(
            await call(
                ctx,
                "POST",
                "/v1/documents/parse",
                capability="Document parsing",
                data=form,
                files={"file": (name, data, mime)},
            )
        )
        # Per-page markdown already carries the whole document; don't send it twice.
        if parsed.get("pages"):
            parsed.pop("markdown", None)
        return parsed

    @server.tool(annotations=COMPUTE)
    async def detect_pii(
        ctx: Context,
        text: Annotated[str, Field(description="Text to scan.")],
        entity_types: Annotated[
            list[str] | None,
            Field(description="Only these types (e.g. EMAIL, PHONE, IBAN, PERSON). Omit for all."),
        ] = None,
        min_score: Annotated[
            float | None, Field(ge=0.0, le=1.0, description="Drop weaker spans.")
        ] = None,
        model: Annotated[
            str | None,
            Field(
                description="Deployed encoder (e.g. gliner-multi-pii) to also catch names and "
                "addresses; omit for pattern rules only."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Find personal data (names, emails, phones, IBANs, addresses...) in text. Returns
        each span with its type, offsets and score. Does not change the text."""
        analyzers = ["regex", "model"] if model else ["regex"]
        body: dict[str, Any] = {"text": text, "analyzers": analyzers}
        body.update(_present(entity_types=entity_types, min_score=min_score, model=model))
        data = _as_dict(
            await call(
                ctx, "POST", "/v1/security/pii/detect", capability="PII detection", json=body
            )
        )
        results = data.pop("results", None) or [{}]
        return {"spans": results[0].get("spans", []), **data}

    @server.tool(annotations=SIDE_EFFECT)
    async def anonymize_text(
        ctx: Context,
        text: Annotated[str, Field(description="Text to anonymize.")],
        operator: Annotated[
            Literal["placeholder", "mask", "redact", "hash", "pseudonymize"],
            Field(
                description="placeholder -> <EMAIL_1>, mask -> ****1234, redact removes it, "
                "hash, or pseudonymize (realistic fake value)."
            ),
        ] = "placeholder",
        entity_types: Annotated[
            list[str] | None, Field(description="Only these types. Omit for all.")
        ] = None,
        reversible: Annotated[
            bool,
            Field(
                description="Keep the originals in a short-lived vault and return a "
                "vault_token for deanonymize_text."
            ),
        ] = False,
    ) -> dict[str, Any]:
        """Mask personal data in text before it goes anywhere else (e.g. to a frontier
        model). With reversible=true, keep the vault_token to restore the originals later."""
        body: dict[str, Any] = {
            "text": text,
            "default_operator": operator,
            "reversible": reversible,
        }
        body.update(_present(entity_types=entity_types))
        return _as_dict(
            await call(ctx, "POST", "/v1/security/anonymize", capability="Anonymization", json=body)
        )

    @server.tool(annotations=SIDE_EFFECT)
    async def deanonymize_text(
        ctx: Context,
        text: Annotated[str, Field(description="Text with placeholders from anonymize_text.")],
        vault_token: Annotated[str, Field(description="The vault_token anonymize_text returned.")],
    ) -> dict[str, Any]:
        """Restore the original personal data in text that anonymize_text masked with
        reversible=true (e.g. a frontier model's answer). Fails once the token expires."""
        return _as_dict(
            await call(
                ctx,
                "POST",
                "/v1/security/deanonymize",
                capability="De-anonymization",
                json={"text": text, "vault_token": vault_token},
            )
        )

    @server.tool(annotations=COMPUTE)
    async def check_prompt(
        ctx: Context,
        text: Annotated[str, Field(description="Prompt or content to check.")],
        checks: Annotated[
            list[GuardrailCheck] | None,
            Field(description="Checks to run. Omit for all."),
        ] = None,
        denylist: Annotated[
            list[str] | None, Field(description="Topics/terms for the topic_denylist check.")
        ] = None,
        model: Annotated[
            str | None,
            Field(description="Classifier deployment layered on the heuristics; omit for none."),
        ] = None,
    ) -> dict[str, Any]:
        """Check untrusted text (user input, a fetched page, a tool result) for prompt
        injection, jailbreaks, leaked secrets or personal data before acting on it. Returns
        verdict allow / flag / block with per-check reasons; block is a normal answer."""
        body: dict[str, Any] = {"text": text}
        body.update(_present(checks=checks, denylist=denylist, model=model))
        return _as_dict(
            await call(
                ctx, "POST", "/v1/security/guardrails/check", capability="Guardrails", json=body
            )
        )

    @server.tool(annotations=READ_ONLY)
    async def search_collection(
        ctx: Context,
        collection: Annotated[str, Field(description="Collection name.")],
        query: Annotated[str, Field(description="What to look for.")],
        top_k: Annotated[int, Field(ge=1, le=50, description="Max passages.")] = 8,
        rerank_model: Annotated[
            str | None, Field(description="Reranker deployment to reorder the hits.")
        ] = None,
    ) -> dict[str, Any]:
        """Search an indexed document collection (hybrid keyword + vector) and return the
        best-matching passages (hits) with their filename and page. Use ask_collection for
        an answer."""
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        body.update(_present(rerank_model=rerank_model))
        return _as_dict(
            await call(
                ctx,
                "POST",
                f"/v1/documents/collections/{_seg(collection)}/search",
                capability="Collection search",
                json=body,
            )
        )

    @server.tool(annotations=READ_ONLY)
    async def ask_collection(
        ctx: Context,
        collection: Annotated[str, Field(description="Collection name.")],
        question: Annotated[str, Field(description="Question to answer from the documents.")],
        model: Annotated[
            str, Field(description="Chat deployment writing the answer, e.g. lfm2.5-350m.")
        ],
        top_k: Annotated[int, Field(ge=1, le=20, description="Passages to ground on.")] = 6,
        rerank_model: Annotated[
            str | None, Field(description="Reranker deployment to reorder the passages.")
        ] = None,
    ) -> dict[str, Any]:
        """Answer a question from an indexed document collection with [n] citations to the
        documents and pages used. refused=true (with a reason) when nothing relevant is
        indexed: a normal answer, not an error."""
        body: dict[str, Any] = {"question": question, "model": model, "top_k": top_k}
        body.update(_present(rerank_model=rerank_model))
        return _as_dict(
            await call(
                ctx,
                "POST",
                f"/v1/documents/collections/{_seg(collection)}/ask",
                capability="Collection Q&A",
                json=body,
            )
        )

    @server.tool(annotations=SIDE_EFFECT)
    async def run_workflow(
        ctx: Context,
        workflow: Annotated[str, Field(description="Saved workflow name (see resource adbi://workflows).")],
        input: Annotated[  # noqa: A002 - the name agents expect
            dict[str, Any] | None, Field(description="The workflow's input values.")
        ] = None,
        wait_seconds: Annotated[
            int,
            Field(
                ge=0,
                le=MAX_WAIT_SECONDS,
                description="Wait up to this long for the run to finish; 0 returns at once.",
            ),
        ] = 0,
    ) -> dict[str, Any]:
        """Start a saved multi-step workflow (e.g. parse -> extract -> anonymize). Returns
        the run_id; poll get_run for status and step outputs, or set wait_seconds."""
        started = await call(
            ctx,
            "POST",
            f"/v1/workflows/{_seg(workflow)}/runs",
            capability="Workflow run",
            json={"input": input or {}, "trigger": "api"},
        )
        started = _as_dict(started)
        run_id = started.get("run_id")
        if not wait_seconds or not run_id:
            return {**started, "next": "Call get_run with this run_id for status and outputs."}
        deadline = time.monotonic() + wait_seconds
        record = started
        while time.monotonic() < deadline:
            await asyncio.sleep(min(POLL_SECONDS, max(0.0, deadline - time.monotonic())))
            record = _as_dict(await _get_run(ctx, str(run_id)))
            if record.get("status") in _TERMINAL_RUN_STATES:
                return record
        return {**record, "run_id": run_id, "next": "Still running: call get_run later."}

    async def _get_run(ctx: Context, run_id: str) -> Any:
        path = f"/v1/workflows/runs/{_seg(run_id)}"
        return await call(ctx, "GET", path, capability="Workflow run")

    @server.tool(annotations=READ_ONLY)
    async def get_run(
        ctx: Context,
        run_id: Annotated[str, Field(description="The run_id run_workflow returned.")],
    ) -> dict[str, Any]:
        """Status and per-step outputs/errors of a workflow run."""
        return _as_dict(await _get_run(ctx, run_id))

    @server.tool(annotations=COMPUTE)
    async def chat_small_model(
        ctx: Context,
        prompt: Annotated[str, Field(description="The user message.")],
        model: Annotated[
            str, Field(description="Deployed model, e.g. lfm2.5-350m (see list_capabilities).")
        ],
        system: Annotated[str | None, Field(description="Optional system prompt.")] = None,
        max_tokens: Annotated[int, Field(ge=1, le=8192)] = 512,
        temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.0,
    ) -> dict[str, Any]:
        """Delegate a simple, well-scoped text task (classify, summarise, rewrite, short
        answer) to a small self-hosted model: cheaper and keeps data in-house."""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        data = _as_dict(
            await call(
                ctx,
                "POST",
                "/v1/chat/completions",
                capability="Chat",
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                },
            )
        )
        choices = data.get("choices") or []
        if not choices:
            raise ToolError(f"Chat: the model returned no answer: {json.dumps(data)[:300]}")
        choice = choices[0]
        return {
            "model": data.get("model", model),
            "content": (choice.get("message") or {}).get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
        }

    @server.tool(annotations=COMPUTE)
    async def embed_texts(
        ctx: Context,
        texts: Annotated[
            list[str],
            Field(min_length=1, max_length=MAX_EMBED_TEXTS, description="Texts to embed."),
        ],
        model: Annotated[str, Field(description="Deployed embedding model name.")],
    ) -> dict[str, Any]:
        """Embed texts into vectors with a self-hosted embedding model (for similarity or
        clustering you compute yourself). Returns one vector per text, in order."""
        data = _as_dict(
            await call(
                ctx,
                "POST",
                "/v1/embeddings",
                capability="Embeddings",
                json={"model": model, "input": texts},
            )
        )
        rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
        vectors = [r.get("embedding") for r in rows]
        return {
            "model": data.get("model", model),
            "dimensions": len(vectors[0]) if vectors and vectors[0] else 0,
            "embeddings": vectors,
        }

    @server.tool(annotations=READ_ONLY)
    async def list_capabilities(ctx: Context) -> dict[str, Any]:
        """What this ADBI platform offers right now: which of these tools its API
        serves, its product lines, and the deployed models (names for model /
        model_profile)."""
        platform = client(ctx)
        products = await call(ctx, "GET", "/v1/platform/products", capability="Products")
        result: dict[str, Any] = {"base_url": cfg.base_url, "products": products}
        try:
            listed = await platform.request("GET", "/v1/models", capability="Models")
            result["models"] = [
                m.get("id") for m in _as_dict(listed).get("data", []) if isinstance(m, dict)
            ]
        except PlatformError as exc:
            result["models"] = {"error": str(exc)}
        try:
            spec = _as_dict(
                await platform.request("GET", "/openapi.json", capability="API description")
            )
            served = set((spec.get("paths") or {}).keys())
            result["tools"] = {
                tool: "available" if route in served else "not deployed"
                for tool, route in TOOL_ROUTES.items()
            }
        except PlatformError as exc:
            result["tools"] = {"error": str(exc)}
        return result

    @server.resource(
        "adbi://schemas",
        name="schemas",
        description="Saved custom extraction schemas (for dynamic_schema_name).",
        mime_type="application/json",
    )
    async def schemas_resource() -> str:
        return await _read_json(client(None), "/v1/studio/schemas/dynamic", "Schemas")

    @server.resource(
        "adbi://schemas/{name}",
        name="schema",
        description="One saved custom extraction schema, with its fields.",
        mime_type="application/json",
    )
    async def schema_resource(name: str, ctx: Context) -> str:
        return await _read_json(
            client(ctx), f"/v1/studio/schemas/dynamic/{_seg(name)}", "Schema"
        )

    @server.resource(
        "adbi://workflows",
        name="workflows",
        description="Saved workflows (names for run_workflow) with their steps.",
        mime_type="application/json",
    )
    async def workflows_resource() -> str:
        return await _read_json(client(None), "/v1/workflows", "Workflows")

    @server.resource(
        "adbi://workflows/{name}",
        name="workflow",
        description="One saved workflow: its steps and their parameters.",
        mime_type="application/json",
    )
    async def workflow_resource(name: str, ctx: Context) -> str:
        return await _read_json(client(ctx), f"/v1/workflows/{_seg(name)}", "Workflow")

    return server


def build_http_app(
    server: MCPServer, *, allowed_hosts: list[str] | None = None
) -> Starlette:
    """Stateless streamable-HTTP app at ``/mcp`` that forwards each caller's API key.

    ``allowed_hosts`` (e.g. ``mcp.example.com``) adds Host values accepted on top
    of loopback, for a reverse proxy that preserves Host.
    """
    security = None
    if allowed_hosts:
        loopback = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
        hosts = loopback + [h for name in allowed_hosts for h in (name, f"{name}:*")]
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=[f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")],
        )
    app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=security,
        # base64 inflates by 4/3: room for a MAX_FILE_BYTES document plus JSON framing.
        max_request_body_size=MAX_FILE_BYTES * 4 // 3 + 64 * 1024,
    )
    app.add_middleware(_CallerKeyMiddleware)
    return app


class _CallerKeyMiddleware:
    """Exposes the HTTP caller's key to handlers that get no Context (static resources)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        token = _request_api_key.set(caller_api_key(headers))
        try:
            await self.app(scope, receive, send)
        finally:
            _request_api_key.reset(token)


async def _read_json(platform: PlatformClient, path: str, capability: str) -> str:
    try:
        data = await platform.request("GET", path, capability=capability)
    except PlatformError as exc:
        raise ResourceError(str(exc)) from exc
    return json.dumps(data, indent=2, default=str)


def read_document(
    file_path: str | None,
    content_base64: str | None,
    filename: str | None,
    allow_local_files: bool,
) -> tuple[str, bytes, str]:
    """``(name, bytes, mime)`` from a local path or base64; ValueError with guidance."""
    if bool(file_path) == bool(content_base64):
        raise ValueError("Give exactly one of file_path or content_base64 (+ filename).")
    if file_path:
        if not allow_local_files:
            raise ValueError(
                "file_path is disabled on this HTTP server; send content_base64 + filename instead."
            )
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ValueError(f"No file at {file_path!r} on the MCP server's machine.")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        name, data = path.name, path.read_bytes()
    else:
        if not filename:
            raise ValueError(
                "filename (with extension, e.g. invoice.pdf) is required with content_base64."
            )
        try:
            data = base64.b64decode(content_base64 or "", validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("content_base64 is not valid base64.") from exc
        if not data:
            raise ValueError("content_base64 decodes to an empty file.")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        name = Path(filename).name
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return name, data, mime


def _present(**values: Any) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None and v != ""}


def _seg(value: str) -> str:
    return quote(value, safe="")


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {"result": value}
