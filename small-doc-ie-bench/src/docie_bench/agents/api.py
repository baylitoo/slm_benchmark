"""Agents endpoints: registry CRUD for the Studio tab + the OpenAI surface.

Two audiences, one router:

* The **Studio Agents tab** manages configurations — ``GET/POST /v1/agents``,
  ``GET /v1/agents/templates``, ``PUT/DELETE /v1/agents/{name}``.
* **Agents platforms** consume agents as OpenAI models. Point an OpenAI client
  at ``base_url = <api>/v1/agents`` (``/models`` lists every enabled agent,
  ``/chat/completions`` routes by the ``model`` field) or at the per-agent
  ``base_url = <api>/v1/agents/{name}`` for a single-agent credential scope.

Auth: the same tenant guard as every privileged router, but accepting the key
from ``Authorization: Bearer …`` as well as ``x-api-key`` — OpenAI SDKs send
the former by default, so an external platform needs no header customization.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from docie_bench.agents import runtime
from docie_bench.agents.registry import (
    AgentConflictError,
    AgentNotFoundError,
    AgentRegistry,
    AgentRegistryError,
)
from docie_bench.agents.runtime import AgentError, complete_agent
from docie_bench.agents.spec import AgentSpec
from docie_bench.agents.templates import AGENT_TEMPLATES, template_by_id
from docie_bench.evaluators.capture import (
    MAX_STORED_CHARS,
    completion_text,
    completion_tool_calls,
    schedule_capture,
)
from docie_bench.openai_protocol import openai_error, single_chunk_stream, sse_event
from docie_bench.permissions import require
from docie_bench.security import TenantContext, get_quota_manager
from docie_bench.studio import usage_store
from docie_bench.telemetry import AGENT_LATENCY, AGENT_PII_DETECTED, AGENT_REQUESTS

# Bound on the disposable usage-frame scan buffer for a raw-relayed stream
# (see _serve_raw_stream) -- mirrors chat_api._SSE_USAGE_SCAN_LIMIT: a
# single SSE line ought to be at most one completion frame's worth of JSON.
_SSE_USAGE_SCAN_LIMIT = 262_144


async def agents_tenant_guard(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> AsyncIterator[TenantContext]:
    """tenant_guard, plus ``Authorization: Bearer`` for stock OpenAI clients."""
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    manager = get_quota_manager()
    context = manager.authenticate(key, request.client.host if request.client else None)
    manager.acquire(context)
    try:
        yield context
    finally:
        manager.release(context)


router = APIRouter(
    prefix="/v1/agents", tags=["agents"], dependencies=[Depends(agents_tenant_guard)]
)

# One pooled client for all upstream forwards (module-level because the router
# outlives any single request). Tests inject a MockTransport via
# `configure_http_transport`.
_http_client: httpx.AsyncClient | None = None
_transport_override: httpx.AsyncBaseTransport | None = None


def _client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(transport=_transport_override)
    return _http_client


def configure_http_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Test seam: route upstream forwards through ``transport`` (None resets)."""
    global _http_client, _transport_override
    _transport_override = transport
    _http_client = None


def _registry() -> AgentRegistry:
    # Fresh per request — reads the shared agents.json (see registry docstring).
    return AgentRegistry()


def _spec_view(spec: AgentSpec) -> dict[str, Any]:
    view = spec.model_dump(mode="json")
    # The addressable OpenAI-compatible base path for this agent (the UI
    # prepends the public API origin).
    view["endpoint"] = f"/v1/agents/{spec.name}"
    return view


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, AgentNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, AgentConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, AgentRegistryError):
        return HTTPException(status_code=500, detail=str(exc))
    raise exc


# ---------------------------------------------------------------------------
# Registry CRUD (the Studio tab). Literal paths are declared before /{name}.
# ---------------------------------------------------------------------------


class CreateAgentRequest(BaseModel):
    name: str
    template: str | None = None
    kind: str | None = None
    display_name: str | None = None
    description: str | None = None
    model_profile: str | None = None
    system_prompt: str | None = None
    options: dict[str, Any] | None = None
    enabled: bool = True


class UpdateAgentRequest(BaseModel):
    display_name: str | None = None
    description: str | None = None
    model_profile: str | None = None
    system_prompt: str | None = None
    options: dict[str, Any] | None = None
    enabled: bool | None = None


@router.get("")
async def list_agents() -> list[dict[str, Any]]:
    try:
        return [_spec_view(spec) for spec in _registry().list()]
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc


@router.post("", status_code=201, dependencies=[require("agents:write", guard=agents_tenant_guard)])
async def create_agent(payload: CreateAgentRequest) -> dict[str, Any]:
    template = template_by_id(payload.template) if payload.template else None
    if payload.template and template is None:
        raise HTTPException(status_code=400, detail=f"unknown template {payload.template!r}")

    kind = payload.kind or (template["kind"] if template else None)
    if not kind:
        raise HTTPException(status_code=400, detail="either 'template' or 'kind' is required")

    defaults: dict[str, Any] = dict(template["defaults"]) if template else {}
    options = dict(defaults.get("options") or {})
    if payload.options:
        options.update(payload.options)
    system_prompt = (
        payload.system_prompt
        if payload.system_prompt is not None
        else defaults.get("system_prompt")
    )

    try:
        spec = AgentSpec(
            name=payload.name,
            kind=kind,  # type: ignore[arg-type]  # pydantic re-validates the literal
            display_name=payload.display_name
            or (template["display_name"] if template else payload.name),
            description=payload.description or (template["description"] if template else ""),
            model_profile=payload.model_profile,
            system_prompt=system_prompt,
            options=options,
            enabled=payload.enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return _spec_view(_registry().create(spec))
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc


@router.get("/templates")
async def list_templates() -> list[dict[str, Any]]:
    return AGENT_TEMPLATES


# ---------------------------------------------------------------------------
# OpenAI surface — platform-wide (base_url = <api>/v1/agents).
# ---------------------------------------------------------------------------


def _openai_model(spec: AgentSpec) -> dict[str, Any]:
    return {"id": spec.name, "object": "model", "created": 0, "owned_by": "docie-agents"}


@router.get("/models")
async def list_agent_models() -> dict[str, Any]:
    try:
        specs = _registry().list()
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc
    return {
        "object": "list",
        "data": [_openai_model(spec) for spec in specs if spec.enabled],
    }


def _record_agent_usage(
    spec: AgentSpec, tenant: TenantContext, started: float, outcome: Any
) -> None:
    """One usage-ledger row per agent completion (#261) — the same seam
    chat_api._record_usage_outcome uses for the generic surfaces, with the
    agent NAME as ``deployment`` so the Usage view's per-deployment grouping
    lines each agent up on its own row. ``tool_calls`` rides along when the
    request ran the tool loop — never present on an error outcome or a
    tool-less agent.

    The completion's own ``docie_agent.tool_calls`` (#262) carries each
    call's full ``arguments``/``result`` for the live "Try it" trace view;
    only ``tool``/``status``/``latency_ms`` are persisted here — the ledger
    is an aggregate stats table (``usage_store.aggregate_usage``), not a
    place to durably store arbitrary tool payloads (a document, an OCR
    dump) on every request.
    """
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tool_calls: list[dict[str, Any]] | None = None
    status = "error" if isinstance(outcome, AgentError) else "ok"
    if isinstance(outcome, dict):
        usage = outcome.get("usage")
        if isinstance(usage, dict):
            raw_prompt = usage.get("prompt_tokens")
            raw_completion = usage.get("completion_tokens")
            prompt_tokens = raw_prompt if isinstance(raw_prompt, int) else None
            completion_tokens = raw_completion if isinstance(raw_completion, int) else None
        docie_agent = outcome.get("docie_agent")
        if isinstance(docie_agent, dict):
            raw_calls = docie_agent.get("tool_calls")
            if isinstance(raw_calls, list):
                tool_calls = [
                    {
                        "tool": c.get("tool"),
                        "status": c.get("status"),
                        "latency_ms": c.get("latency_ms"),
                    }
                    for c in raw_calls
                    if isinstance(c, dict)
                ]
    usage_store.record_usage(
        deployment=spec.name,
        surface="agent",
        tenant_id=tenant.tenant_id,
        latency_ms=int((time.monotonic() - started) * 1000),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        status=status,
        tool_calls=tool_calls,
        api_key_id=tenant.api_key_id,
    )


def _agent_stream_strategy(spec: AgentSpec) -> str:
    """Which streaming strategy a ``stream: true`` request against this
    agent gets: ``"raw"`` (real per-token SSE relay of the upstream's own
    chunks), ``"queue"`` (a per-round/per-step JSON event relay — no
    meaningful token stream exists across a tool-calling round or a
    workflow step boundary), or ``"buffered"`` (the legacy behavior: the
    full response is awaited, then re-emitted as ONE SSE chunk).

    ``proxy_security`` always needs the complete response buffered before
    it can redact PII — streaming raw, unredacted tokens to the client and
    fixing it up after the fact isn't an option, so it stays ``"buffered"``
    regardless of ``stream``. Grammar-constrained structured extraction
    (``ocr_extract``/``vision`` with a schema, or a ``policy:`` extractor)
    runs through ``_complete_structured_document``'s ``ExtractionService``,
    a code path with no streaming hookup at all (and, per #346's design
    review, grammar-constrained JSON is not a good streaming candidate
    regardless — see the PR description) — also ``"buffered"``. Plain
    ``ocr`` OCR-only/pipeline modes have no upstream chat call to stream in
    the first place (a local OCR backend, or ``serving/solutions.py``'s
    separate ``PipelineSolution`` adapter) — also ``"buffered"``, since
    faking one SSE chunk around an already-instant local result is exactly
    right there, not a compromise.
    """
    if spec.kind == "proxy_security":
        return "buffered"
    if spec.kind == "custom":
        return "queue" if runtime.agent_wants_tool_loop(spec) else "raw"
    if spec.kind == "workflow":
        return "queue"
    if spec.kind == "ocr" and runtime.ocr_agent_supports_raw_stream(spec):
        return "raw"
    return "buffered"


async def _serve_completion(spec: AgentSpec, request: Request, tenant: TenantContext) -> Any:
    try:
        body = await request.json()
    except ValueError:
        return openai_error(
            "request body must be valid JSON",
            status_code=400,
            error_type="invalid_request_error",
        )
    if not isinstance(body, dict):
        return openai_error(
            "request body must be a JSON object",
            status_code=400,
            error_type="invalid_request_error",
        )
    runtime.bind_session(body)
    wants_stream = bool(body.get("stream"))
    started = time.monotonic()

    if wants_stream:
        strategy = _agent_stream_strategy(spec)
        if strategy == "raw":
            return await _serve_raw_stream(spec, body, tenant, started)
        if strategy == "queue":
            return await _serve_queue_stream(spec, body, tenant, started)
        # strategy == "buffered": fall through to the full-buffer path below,
        # same as every non-streaming request, then fake a single SSE chunk.

    try:
        completion = await complete_agent(spec, body, http_client=_client())
    except AgentError as exc:
        # The error_type IS the outcome taxonomy (pii_blocked, guard_unavailable,
        # upstream_error, ...) — the Observability dashboard groups on it.
        AGENT_REQUESTS.labels(spec.name, spec.kind, exc.error_type).inc()
        AGENT_LATENCY.labels(spec.name, spec.kind).observe(time.monotonic() - started)
        _record_agent_usage(spec, tenant, started, exc)
        return openai_error(exc.message, status_code=exc.status_code, error_type=exc.error_type)
    AGENT_REQUESTS.labels(spec.name, spec.kind, "ok").inc()
    AGENT_LATENCY.labels(spec.name, spec.kind).observe(time.monotonic() - started)
    _record_pii_metrics(spec.name, completion)
    _record_agent_usage(spec, tenant, started, completion)
    _capture(spec, tenant, body, completion_text(completion), completion_tool_calls(completion))
    if wants_stream:
        return _single_chunk_sse(completion)
    return JSONResponse(completion)


async def _serve_raw_stream(
    spec: AgentSpec, body: dict[str, Any], tenant: TenantContext, started: float
) -> Any:
    """Real per-token SSE relay: the upstream's own streaming chunks are
    forwarded to the client as they arrive, instead of being buffered and
    re-emitted as one fake chunk. Connection/upstream-4xx failures are
    resolved before any byte is relayed, so those still map to a normal
    JSON error response — only a genuine mid-stream event stream ever
    reaches ``StreamingResponse`` here.
    """
    try:
        status_code, media_type, byte_iterator = await runtime.stream_agent_raw(
            spec, dict(body), http_client=_client()
        )
    except AgentError as exc:
        AGENT_REQUESTS.labels(spec.name, spec.kind, exc.error_type).inc()
        AGENT_LATENCY.labels(spec.name, spec.kind).observe(time.monotonic() - started)
        _record_agent_usage(spec, tenant, started, exc)
        return openai_error(exc.message, status_code=exc.status_code, error_type=exc.error_type)

    async def relay() -> AsyncIterator[bytes]:
        # Bytes are relayed to the caller completely unchanged; a SECOND,
        # disposable line-buffer is fed the same bytes to look for the
        # final frame's usage block, mirroring
        # chat_api._stream_chat_completions -- this must never become a
        # de-facto buffering point for what the client receives.
        usage: dict[str, Any] | None = None
        text_parts: list[str] = []
        text_chars = 0
        completed = False
        # Capture needs proof the answer is whole: a terminal frame ([DONE] or
        # a finish_reason) and no error frame. A stream the upstream cut off,
        # or that carried an error, would be judged as if it were the run.
        finished = False
        errored = False
        parse_buffer: bytearray | None = bytearray()
        try:
            async for chunk in byte_iterator:
                yield chunk
                if parse_buffer is not None:
                    parse_buffer += chunk
                    if len(parse_buffer) > _SSE_USAGE_SCAN_LIMIT:
                        parse_buffer = None
                        continue
                    *lines, parse_buffer = parse_buffer.split(b"\n")
                    parse_buffer = bytearray(parse_buffer)
                    for raw_line in lines:
                        line = bytes(raw_line).strip()
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[len(b"data:") :].strip()
                        if payload == b"[DONE]":
                            finished = True
                            continue
                        if payload == b"":
                            continue
                        try:
                            frame = json.loads(payload)
                        except ValueError:
                            continue
                        if not isinstance(frame, dict):
                            continue
                        if isinstance(frame.get("usage"), dict):
                            usage = frame["usage"]
                        if frame.get("error") is not None:
                            errored = True
                        if _finish_reason(frame):
                            finished = True
                        # The stored answer is capped anyway: stop collecting
                        # there rather than holding a long stream in memory.
                        if text_chars < MAX_STORED_CHARS:
                            text = _delta_text(frame)
                            text_parts.append(text)
                            text_chars += len(text)
            completed = True
        finally:
            AGENT_REQUESTS.labels(spec.name, spec.kind, "ok").inc()
            AGENT_LATENCY.labels(spec.name, spec.kind).observe(time.monotonic() - started)
            outcome = {"usage": usage} if usage is not None else {}
            _record_agent_usage(spec, tenant, started, outcome)
            # Only a stream that ran to its end, finished cleanly and whose
            # every line could be scanned (no single line over the scan limit)
            # is captured: a partial answer would be judged as the whole run.
            if completed and finished and not errored and parse_buffer is not None:
                _capture(spec, tenant, body, "".join(text_parts), [])

    return StreamingResponse(relay(), status_code=status_code, media_type=media_type)


async def _serve_queue_stream(
    spec: AgentSpec, body: dict[str, Any], tenant: TenantContext, started: float
) -> Any:
    """Per-round/per-step JSON event relay (a ``custom`` agent with
    ``options.mcp_servers``, or a ``workflow``) — see
    ``runtime.stream_agent_events`` for the event vocabulary
    (``tool_call``/``step``/``content``/``error``). Never raises: every
    failure surfaces as its own ``error`` event so the stream always
    terminates with ``data: [DONE]``, same convention
    ``chat_api._stream_chat_with_mcp_tools`` uses.
    """

    async def relay() -> AsyncIterator[bytes]:
        outcome: dict[str, Any] | AgentError | None = None
        try:
            async for event in runtime.stream_agent_events(spec, dict(body), http_client=_client()):
                if event["type"] == "content":
                    completion = event["completion"]
                    outcome = completion
                    _record_pii_metrics(spec.name, completion)
                elif event["type"] == "error":
                    error = event["error"]
                    outcome = AgentError(
                        str(error.get("message", "")),
                        status_code=500,
                        error_type=str(error.get("type") or "internal_error"),
                    )
                yield sse_event(event)
        finally:
            label = outcome.error_type if isinstance(outcome, AgentError) else "ok"
            AGENT_REQUESTS.labels(spec.name, spec.kind, label).inc()
            AGENT_LATENCY.labels(spec.name, spec.kind).observe(time.monotonic() - started)
            if outcome is None:
                outcome = AgentError(
                    "stream ended with no content", status_code=500, error_type="internal_error"
                )
            _record_agent_usage(spec, tenant, started, outcome)
            if isinstance(outcome, dict):
                _capture(
                    spec, tenant, body, completion_text(outcome), completion_tool_calls(outcome)
                )
        yield b"data: [DONE]\n\n"

    return StreamingResponse(relay(), media_type="text/event-stream")


def _finish_reason(frame: Any) -> str | None:
    try:
        reason = frame["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return reason if isinstance(reason, str) and reason else None


def _delta_text(frame: Any) -> str:
    try:
        content = frame["choices"][0]["delta"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    return content if isinstance(content, str) else ""


def _capture(
    spec: AgentSpec,
    tenant: TenantContext,
    body: dict[str, Any],
    output: str,
    tool_calls: list[dict[str, Any]],
) -> None:
    schedule_capture(
        agent=spec.name,
        agent_kind=spec.kind,
        tenant_id=tenant.tenant_id,
        api_key_id=tenant.api_key_id,
        body=body,
        output=output,
        tool_calls=tool_calls,
    )


def _record_pii_metrics(agent_name: str, completion: dict[str, Any]) -> None:
    """Count detected entities from the proxy's report (types+counts only)."""
    report = completion.get("docie_agent")
    pii = report.get("pii") if isinstance(report, dict) else None
    if not isinstance(pii, dict):
        return
    for entry in pii.get("entities") or []:
        if isinstance(entry, dict) and entry.get("type"):
            AGENT_PII_DETECTED.labels(agent_name, str(entry["type"])).inc(
                int(entry.get("count", 0) or 0)
            )


@router.post("/chat/completions")
async def agents_chat_completions(
    request: Request, tenant: Annotated[TenantContext, Depends(agents_tenant_guard)]
) -> Any:
    # Peek at the model field for routing; _serve_completion re-reads the body
    # (Starlette caches it, so the double read is free). Redeclaring
    # agents_tenant_guard here reuses the router-level dependency's cached
    # result for this request rather than re-authenticating.
    try:
        body = await request.json()
    except ValueError:
        body = None
    model = body.get("model", "") if isinstance(body, dict) else ""
    if not model:
        return openai_error(
            "missing required 'model' field (an agent name)",
            status_code=400,
            error_type="invalid_request_error",
        )
    try:
        spec = _registry().get(str(model))
    except AgentNotFoundError:
        return openai_error(
            f"model {model!r} is not a configured agent",
            status_code=404,
            error_type="model_not_found",
        )
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc
    return await _serve_completion(spec, request, tenant)


# ---------------------------------------------------------------------------
# Per-agent routes (base_url = <api>/v1/agents/{name}) + CRUD by name.
# ---------------------------------------------------------------------------


@router.get("/{name}")
async def get_agent(name: str) -> dict[str, Any]:
    try:
        return _spec_view(_registry().get(name))
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc


@router.put("/{name}", dependencies=[require("agents:write", guard=agents_tenant_guard)])
async def update_agent(name: str, payload: UpdateAgentRequest) -> dict[str, Any]:
    patch = payload.model_dump(exclude_unset=True)
    try:
        return _spec_view(_registry().update(name, patch))
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc


@router.delete("/{name}", dependencies=[require("agents:write", guard=agents_tenant_guard)])
async def delete_agent(name: str) -> dict[str, Any]:
    try:
        _registry().delete(name)
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc
    return {"deleted": name}


@router.get("/{name}/models")
async def agent_models(name: str) -> dict[str, Any]:
    """Single-agent OpenAI model list, so `base_url=<api>/v1/agents/{name}` works."""
    try:
        spec = _registry().get(name)
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc
    return {"object": "list", "data": [_openai_model(spec)] if spec.enabled else []}


@router.post("/{name}/chat/completions")
async def agent_chat_completions(
    name: str, request: Request, tenant: Annotated[TenantContext, Depends(agents_tenant_guard)]
) -> Any:
    try:
        spec = _registry().get(name)
    except AgentNotFoundError:
        return openai_error(
            f"model {name!r} is not a configured agent",
            status_code=404,
            error_type="model_not_found",
        )
    except AgentRegistryError as exc:
        raise _http_error(exc) from exc
    return await _serve_completion(spec, request, tenant)


def _single_chunk_sse(completion: dict[str, Any]) -> StreamingResponse:
    """Emit a finished completion as one OpenAI SSE chunk (stream clients work;
    agents buffer anyway because of the post-processing pass)."""
    choices = completion.get("choices") or [{}]
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") or {}
    chunk = {
        "id": completion.get("id", "chatcmpl-agent"),
        "object": "chat.completion.chunk",
        "created": completion.get("created", 0),
        "model": completion.get("model", ""),
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": message.get("content", "")},
                "finish_reason": first.get("finish_reason", "stop"),
            }
        ],
    }

    return single_chunk_stream(chunk)
