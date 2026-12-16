"""Privacy gateway: OpenAI-compatible proxy masking PII before a frontier provider."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from docie_bench import authz
from docie_bench.platform.security import (
    gateway,
    gateway_benchmark,
    gateway_benchmark_store,
    gateway_egress,
)
from docie_bench.platform.security import upstreams_store as store
from docie_bench.platform.security.gateway import (
    GatewayError,
    GatewayOptions,
    MaskResult,
    Timing,
    Upstream,
)
from docie_bench.platform.security.upstreams_store import UpstreamSpec
from docie_bench.security import TenantContext, TenantDependency
from docie_bench.studio.key_crypto import KeyEncryptionUnavailableError, encryption_configured

router = APIRouter(prefix="/v1/security", tags=["AI Security"])

ANONYMOUS_TENANT = "default"
ChatBody = Annotated[dict[str, Any], Body()]


def _tenant(tenant: TenantContext) -> str:
    """Auth-off traffic shares one tenant instead of one per client IP."""
    return tenant.tenant_id if tenant.authenticated else ANONYMOUS_TENANT


def _require_manage(tenant: TenantContext) -> None:
    legacy = not tenant.authenticated or tenant.operator or tenant.studio_user
    if not authz.decide(tenant, "gateway:write", legacy=legacy):
        raise HTTPException(
            status_code=403,
            detail="Managing gateway upstreams requires a company sign-in or an operator key",
        )


def _store_error(exc: Exception) -> HTTPException:
    if isinstance(exc, store.UpstreamConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, KeyEncryptionUnavailableError | store.UpstreamStorageUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


def _error(exc: GatewayError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.body())


# --- upstream CRUD ----------------------------------------------------------


@router.get("/gateway/upstreams")
def list_upstreams(tenant: TenantDependency) -> dict[str, Any]:
    return {
        "upstreams": store.list_upstreams(tenant_id=_tenant(tenant)),
        "encryption_configured": encryption_configured(),
        "default_base_urls": store.DEFAULT_BASE_URLS,
        "guardrails_available": gateway.guardrails_available(),
    }


def _check_egress(spec: UpstreamSpec) -> None:
    try:
        gateway_egress.check_url(spec.base_url or "")
    except gateway_egress.EgressError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/gateway/upstreams", status_code=201)
def create_upstream(spec: UpstreamSpec, tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant)
    _check_egress(spec)
    try:
        return store.create_upstream(spec, tenant_id=_tenant(tenant))
    except (store.UpstreamStoreError, KeyEncryptionUnavailableError) as exc:
        raise _store_error(exc) from exc


@router.get("/gateway/upstreams/{name}")
def get_upstream(name: str, tenant: TenantDependency) -> dict[str, Any]:
    view = store.get_upstream(name, tenant_id=_tenant(tenant))
    if view is None:
        raise HTTPException(status_code=404, detail=f"no upstream {name!r}")
    return view


@router.put("/gateway/upstreams/{name}")
def update_upstream(name: str, spec: UpstreamSpec, tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant)
    _check_egress(spec)
    try:
        view = store.update_upstream(name, spec, tenant_id=_tenant(tenant))
    except (store.UpstreamStoreError, KeyEncryptionUnavailableError) as exc:
        raise _store_error(exc) from exc
    if view is None:
        raise HTTPException(status_code=404, detail=f"no upstream {name!r}")
    return view


@router.delete("/gateway/upstreams/{name}", status_code=204)
def delete_upstream(name: str, tenant: TenantDependency) -> Response:
    _require_manage(tenant)
    try:
        deleted = store.delete_upstream(name, tenant_id=_tenant(tenant))
    except store.UpstreamStoreError as exc:
        raise _store_error(exc) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"no upstream {name!r}")
    return Response(status_code=204)


# --- chat -------------------------------------------------------------------


@dataclass
class _Prepared:
    upstream: Upstream
    options: GatewayOptions
    model: str
    mask: MaskResult
    guardrails: dict[str, Any] | None
    outbound: gateway.OutboundRequest
    stream: bool
    dropped_params: list[str] = field(default_factory=list)
    destination: gateway_egress.Destination | None = None
    policy: gateway.PolicyOutcome | None = None


def _resolve(name: str, tenant: TenantContext) -> Upstream:
    try:
        upstream = store.resolve_upstream(name, tenant_id=_tenant(tenant))
    except KeyEncryptionUnavailableError as exc:
        raise GatewayError(str(exc), status_code=503, error_type="key_unavailable") from exc
    if upstream is None:
        raise GatewayError(
            f"no upstream {name!r}", status_code=404, error_type="upstream_not_found"
        )
    return upstream


async def _check_egress_now(upstream: Upstream) -> gateway_egress.Destination:
    """Re-resolve before every forward (the DNS answer may differ from save
    time); the forward then connects to exactly the address validated here."""
    try:
        return await asyncio.to_thread(gateway_egress.check_url, upstream.base_url)
    except gateway_egress.EgressError as exc:
        raise GatewayError(
            f"upstream {upstream.name!r} refused by egress policy: {exc}",
            status_code=403,
            error_type="egress_refused",
        ) from exc


async def _prepare(
    name: str, body: dict[str, Any], tenant: TenantContext, timing: Timing | None = None
) -> _Prepared:
    timing = timing or Timing()
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages or [None]):
        raise GatewayError(
            "messages must be a non-empty list", status_code=400, error_type="invalid_request"
        )
    try:
        options = GatewayOptions.model_validate(body.get("adbi") or {})
    except ValidationError as exc:
        raise GatewayError(
            f"invalid adbi options: {exc}", status_code=400, error_type="invalid_request"
        ) from exc
    upstream = _resolve(name, tenant)
    destination = await _check_egress_now(upstream)
    model = gateway.choose_model(upstream, body.get("model"))

    raw_text = gateway.input_text(messages)
    timing.input_chars = len(raw_text)
    begun = gateway.now()
    guard = (
        await gateway.check_guardrails(raw_text, options.guardrails)
        if options.guardrails
        else None
    )
    timing.guardrails = gateway.now() - begun
    if guard is not None and guard["verdict"] == "block":
        raise GatewayError(
            f"request blocked by guardrails ({', '.join(guard['flagged'])})",
            status_code=403,
            error_type="guardrail_blocked",
        )
    begun = gateway.now()
    policy = await gateway.enforce_policy(tenant, raw_text, model)
    timing.policy = gateway.now() - begun
    operators: dict[str, str] = {}
    if policy is not None:
        options = gateway.apply_policy_masking(options, policy.spec)
        operators = gateway.policy_operators(policy.spec)

    begun = gateway.now()
    mask = await gateway.mask_request(body, gateway.build_analyzer(options), operators)
    timing.mask = gateway.now() - begun
    forward = {k: v for k, v in body.items() if k != "adbi"}
    forward.update(mask.extras)
    forward["model"] = model
    forward["messages"] = mask.messages
    dropped = gateway.drop_unsupported(upstream, model, forward)
    stream = bool(forward.get("stream"))
    if not stream:
        forward.pop("stream", None)
        forward.pop("stream_options", None)
    outbound = gateway.build_outbound(upstream, forward)
    return _Prepared(
        upstream, options, model, mask, guard, outbound, stream, dropped, destination, policy
    )


def _verdict(prepared: _Prepared | None, outcome: str) -> str:
    """Audit verdict of a forwarded call: flagged beats masked beats allowed."""
    if outcome != "allow" or prepared is None:
        return {"block": "blocked"}.get(outcome, outcome)
    flagged = (prepared.guardrails or {}).get("verdict") == "flag" or (
        prepared.policy is not None and prepared.policy.decision.action == "flag"
    )
    if flagged:
        return "flagged"
    return "masked" if prepared.mask.counts else "allowed"


def _audit(
    tenant: TenantContext, prepared: _Prepared | None, outcome: str, timing: Timing, chars: int
) -> None:
    """One event per call: counts and durations, never a message or a value.
    Recorded under the caller's own tenant id, the one the Audit page reads."""
    total = timing.total if timing.total is not None else timing.elapsed()
    gateway.audit(
        verdict=_verdict(prepared, outcome),
        tenant_id=tenant.tenant_id,
        api_key_id=tenant.api_key_id,
        entity_counts=prepared.mask.counts if prepared else None,
        latency_ms=round(total * 1000),
        overhead_ms=round(timing.overhead() * 1000),
        input_chars=chars,
    )


@router.post("/gateway/{upstream}/chat/completions")
async def gateway_chat(
    upstream: str, tenant: TenantDependency, body: ChatBody
) -> Response:
    """OpenAI chat completions through ``upstream`` with personal data masked
    on the way out and restored on the way back.

    ``adbi_gateway.timing_ms`` (and the ``x-adbi-gateway-overhead-ms`` /
    ``server-timing`` headers) report what the gateway added, separately from
    the provider round trip. A stream sends the time spent before the provider
    in the headers and the final figures in its last chunk."""
    timing = Timing()
    messages = body.get("messages")
    chars = len(gateway.input_text(messages)) if isinstance(messages, list) else 0
    prepared: _Prepared | None = None
    try:
        prepared = await _prepare(upstream, body, tenant, timing)
        ext = gateway.extension(
            prepared.upstream,
            prepared.model,
            prepared.mask,
            prepared.guardrails,
            prepared.dropped_params,
            policy=prepared.policy,
        )
        client = gateway.http_client(prepared.destination)
        if prepared.stream:
            try:
                response = await gateway.open_stream(
                    prepared.upstream, prepared.outbound, client=client, timing=timing
                )
            except BaseException:
                await client.aclose()
                raise
            done = prepared

            def on_done(outcome: str) -> None:
                _audit(tenant, done, outcome, timing, chars)

            return StreamingResponse(
                gateway.restored_stream(
                    prepared.upstream,
                    response,
                    client=client,
                    model=prepared.model,
                    placeholders=prepared.mask.placeholders,
                    extension=ext,
                    restore=prepared.options.restore,
                    on_done=on_done,
                    timing=timing,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    **timing.headers(),
                },
            )
        async with client:
            completion = await gateway.complete(
                prepared.upstream, prepared.outbound, client=client, timing=timing
            )
        if prepared.options.restore:
            begun = gateway.now()
            gateway.restore_completion(completion, prepared.mask.placeholders)
            timing.restore = gateway.now() - begun
        timing.finish()
        completion["adbi_gateway"] = {**ext, "timing_ms": timing.as_ms()}
        _audit(tenant, prepared, "allow", timing, chars)
        return JSONResponse(completion, headers=timing.headers())
    except GatewayError as exc:
        _audit(tenant, prepared, "block" if exc.status_code == 403 else "error", timing, chars)
        return _error(exc)
    except HTTPException as exc:
        _audit(tenant, prepared, "block" if exc.status_code == 403 else "error", timing, chars)
        raise


@router.post("/gateway/upstreams/{name}/test")
async def dry_run(name: str, tenant: TenantDependency, body: ChatBody) -> Response:
    """Exactly what the gateway would send for ``body`` (masked, translated,
    credentials redacted) without calling the provider."""
    timing = Timing()
    try:
        prepared = await _prepare(name, body, tenant, timing)
    except GatewayError as exc:
        return _error(exc)
    timing.finish()
    return JSONResponse(
        {
            "upstream": prepared.upstream.name,
            "kind": prepared.upstream.kind,
            "model": prepared.model,
            "request": {
                "method": "POST",
                "url": prepared.outbound.url,
                "headers": prepared.outbound.redacted_headers(),
                "body": prepared.outbound.body,
            },
            "masked_counts": dict(sorted(prepared.mask.counts.items())),
            "masked_total": sum(prepared.mask.counts.values()),
            "masked_by_operator": dict(sorted(prepared.mask.operator_counts.items())),
            "guardrails": prepared.guardrails,
            "policy": prepared.policy.view() if prepared.policy else None,
            "dropped_params": prepared.dropped_params,
            "timing_ms": timing.as_ms(),
        }
    )


# --- latency benchmark ------------------------------------------------------


def _run_view(view: dict[str, Any] | None) -> dict[str, Any] | None:
    if view is None:
        return None
    return {k: v for k, v in view.items() if k != "result"} | (view.get("result") or {})


@router.post("/gateway/benchmark", status_code=202)
def start_benchmark(
    tenant: TenantDependency,
    params: Annotated[gateway_benchmark.BenchmarkParams | None, Body()] = None,
) -> dict[str, Any]:
    """Measure the latency the gateway adds on THIS server, by context length.

    Runs in the background (poll ``/gateway/benchmark/latest``), one at a time,
    within ``budget_seconds``. No provider is called."""
    _require_manage(tenant)
    try:
        view = gateway_benchmark.start(
            params or gateway_benchmark.BenchmarkParams(), requested_by=_tenant(tenant)
        )
    except gateway_benchmark.BenchmarkBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"run": _run_view(view)}


@router.get("/gateway/benchmark/latest")
def latest_benchmark(tenant: TenantDependency) -> dict[str, Any]:
    """``latest``: the last run with results (null before the first one);
    ``current``: the run in progress, with ``progress``; ``failed``: a failed
    run more recent than ``latest``."""
    overview = gateway_benchmark_store.overview()
    return {name: _run_view(overview[name]) for name in ("latest", "current", "failed")}


@router.get("/gateway/benchmark/{run_id}")
def get_benchmark(run_id: str, tenant: TenantDependency) -> dict[str, Any]:
    view = gateway_benchmark_store.get_run(run_id)
    if view is None:
        raise HTTPException(status_code=404, detail=f"no benchmark run {run_id!r}")
    return {"run": _run_view(view)}


@router.post("/gateway/benchmark/{run_id}/cancel")
def cancel_benchmark(run_id: str, tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant)
    view = gateway_benchmark.cancel(run_id)
    if view is None:
        raise HTTPException(status_code=404, detail=f"no benchmark run {run_id!r}")
    return {"run": _run_view(view)}
