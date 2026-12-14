from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from docie_bench.agents.api import router as agents_router
from docie_bench.benchmark.routing_config import build_extraction_router
from docie_bench.chat_api import _resolve_or_error
from docie_bench.chat_api import router as chat_router
from docie_bench.extract.routing import (
    ExtractionRouter,
    RoutingPolicy,
    RoutingResult,
    live_routing_audit,
)
from docie_bench.extract.service import ExtractionService, hash_bytes
from docie_bench.inngest.serving_api import router as serving_router
from docie_bench.inngest.serving_api import trigger_deployment_load
from docie_bench.inngest.studio_api import router as studio_router
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.logging_config import configure_logging
from docie_bench.mcp_api import router as mcp_router
from docie_bench.ocr.factory import available_ocr_backends
from docie_bench.openai_protocol import error_payload, queue_stream
from docie_bench.orchestrator.api import configure_orchestrator
from docie_bench.orchestrator.api import router as orchestrator_router
from docie_bench.orchestrator.service import OrchestratorService
from docie_bench.platform.router import platform_router
from docie_bench.platform.workflows.triggers_api import hooks_router as workflow_hooks_router
from docie_bench.review import (
    ReviewConflictError,
    ReviewNotFoundError,
    ReviewValidationError,
    claim_review,
    correct_review,
    decide_review,
    enqueue_review,
    export_annotations,
    get_review,
    get_review_evidence,
    list_reviews,
    release_review,
    review_metrics,
    review_owner,
)
from docie_bench.schemas.api import BenchmarkRunRequest, ExtractTextRequest
from docie_bench.schemas.common import ExtractionResponse
from docie_bench.schemas.extraction import SCHEMA_REGISTRY, schema_json
from docie_bench.schemas.review import (
    AnnotationExportRequest,
    AnnotationExportView,
    ClaimRequest,
    CorrectionRequest,
    DecisionRequest,
    ReleaseRequest,
    ReviewEvidenceView,
    ReviewMetricsView,
    ReviewStatus,
    ReviewTaskCreate,
    ReviewTaskView,
)
from docie_bench.security import (
    TenantContext,
    TenantDependency,
    get_quota_manager,
    read_validated_upload,
    redact_fields,
    sees_all_tenants,
    tenant_guard,
)
from docie_bench.serving import recency
from docie_bench.serving.placement_resolver import (
    STORE_PROFILE_PREFIX,
    PlacementNotFoundError,
    PlacementNotReadyError,
    endpoint_is_loopback,
)
from docie_bench.serving.profile_resolver import (
    ProfileResolutionError,
    resolve_extraction_profile,
)
from docie_bench.settings import get_settings
from docie_bench.storage.audit import record_extraction
from docie_bench.storage.db import dispose_engine, get_session_factory, init_engine
from docie_bench.studio import usage_store
from docie_bench.studio.routing_policies import (
    RoutingPolicyUnavailableError,
    get_routing_policy,
)
from docie_bench.studio_session import mint as mint_studio_session
from docie_bench.studio_session import session_exchange_configured
from docie_bench.studio_session import ttl_for as studio_session_ttl_for
from docie_bench.telemetry import (
    CONTENT_TYPE_LATEST,
    REVIEW_ACTIONS,
    REVIEW_QUEUE_DEPTH,
    generate_metrics,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_engine()
    sessions = get_session_factory()
    configure_orchestrator(OrchestratorService(sessions) if sessions is not None else None)
    settings.ocr_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    settings.annotation_export_dir.mkdir(parents=True, exist_ok=True)
    yield
    dispose_engine()


app = FastAPI(
    title="Small Document IE Benchmark API",
    version="0.1.0",
    lifespan=lifespan,
)
# Privileged/destructive routers (worker lease ops + experiment control, studio
# job triggers, serving control plane) are gated by tenant_guard at include time,
# so every route they expose requires a valid API key (B1). The guard is cached
# per request, so worker routes that also declare `tenant` acquire quota once.
app.include_router(orchestrator_router, dependencies=[Depends(tenant_guard)])
app.include_router(studio_router, dependencies=[Depends(tenant_guard)])
app.include_router(serving_router, dependencies=[Depends(tenant_guard)])
# The agents router carries its own guard (agents_tenant_guard): same manager,
# but the OpenAI surface also accepts `Authorization: Bearer` so stock OpenAI
# SDK clients can consume agents without custom headers.
app.include_router(agents_router)
# Generic OpenAI chat over the serving stack (Playground "Chat" + platform
# surface): POST /v1/chat/completions with model = deployment/profile.
app.include_router(chat_router)
# MCP catalog + registry management (browse/enable/disable/test).
app.include_router(mcp_router)
# ADBI platform v2 product lines (documents, security, workflows).
app.include_router(platform_router, dependencies=[Depends(tenant_guard)])
# Public workflow webhooks authenticate each call themselves (HMAC signature or
# API key), so they sit outside tenant_guard.
app.include_router(workflow_hooks_router)

# Allow the DocIE Studio frontend (separate origin) to call the API from the
# browser. Defaults to the local Studio UI origins; override via
# STUDIO_CORS_ORIGINS (comma-separated). Set "*" explicitly to allow any origin.
_DEFAULT_CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def parse_cors_origins(raw: str | None) -> list[str]:
    """Parse STUDIO_CORS_ORIGINS into an allow-origins list.

    Empty/unset falls back to the explicit localhost Studio origins rather than
    a wildcard, so a networked deployment does not default to allowing any
    origin. Users can still opt into "*" explicitly.
    """
    if raw is None:
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or list(_DEFAULT_CORS_ORIGINS)


_cors_origins = parse_cors_origins(os.getenv("STUDIO_CORS_ORIGINS"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_request_content_length(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            size = int(content_length)
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
        if size < 0:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
        if size > settings.max_request_body_bytes:
            return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    return await call_next(request)


async def resolve_profile(profile_name: str | None) -> ModelProfile:
    """Resolve a request's ``model_profile`` via the shared resolver.

    ``None`` deterministically resolves ``settings.default_model_profile``
    (``studio_default``) FROM ``configs/models.yaml`` — the honest label, not the
    old env-synthesized profile. An unknown name is a 400 (unchanged surface).
    ``store:<name>`` refs resolve via the Postgres placement recorded at deploy
    time. A store model that ISN'T live yet (never deployed, or deployed then
    evicted) doesn't just 404/409 here: it fires the load/deploy itself and
    answers 202 with an ETA, so a caller picking any catalog model gets an
    honest "starting, retry in ~Ns" instead of an error for something one API
    call away from working — the whole point being nobody has to know in
    advance whether a model happens to be warm. A name that isn't in the
    catalog at all still 404s; there's nothing to start. Note: these direct
    endpoints run in the api container, so a name that resolves to a worker-local
    deployment endpoint is unreachable here (deployment routing is supported via
    the worker ``/v1/studio/extract`` path — see profile_resolver).
    """
    try:
        profile = resolve_extraction_profile(model_profile=profile_name)
    except (PlacementNotFoundError, PlacementNotReadyError) as exc:
        store_name = (
            profile_name[len(STORE_PROFILE_PREFIX) :]
            if profile_name and profile_name.startswith(STORE_PROFILE_PREFIX)
            else None
        )
        triggered = await trigger_deployment_load(store_name) if store_name else None
        if triggered is not None:
            name, eta = triggered
            raise HTTPException(
                status_code=202,
                detail={
                    "status": "loading",
                    "deployment": name,
                    "eta_seconds": round(eta, 1),
                    "message": (
                        f"Model {name!r} is starting — this can take a moment "
                        f"the first time. Retry in ~{int(eta)}s."
                    ),
                },
            ) from exc
        status_code = 404 if isinstance(exc, PlacementNotFoundError) else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except ProfileResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if (
        profile_name
        and profile_name.startswith(STORE_PROFILE_PREFIX)
        and endpoint_is_loopback(profile.base_url)
    ):
        # The deploy runtime records its endpoint from the WORKER's point of
        # view; in the documented api/worker compose topology a loopback
        # endpoint is unreachable from this process. Fail fast (worker-only
        # for now) instead of burning timeout_seconds x retries on doomed
        # connects. Deployments recorded with an advertised (non-loopback)
        # endpoint pass this guard untouched.
        raise HTTPException(
            status_code=501,
            detail=(
                f"{profile_name} resolved to {profile.base_url}, which is "
                "loopback on the worker that deployed it and not reachable "
                "from the API. Run the extraction through the worker "
                "(POST /v1/studio/extract) or record a non-loopback "
                "advertised endpoint at deploy time."
            ),
        )
    return profile


async def resolve_extraction_executor(
    *,
    model_profile: str | None,
    routing_policy: str | None,
    proposer_profile: ModelProfile | None = None,
) -> ExtractionService | ExtractionRouter:
    """The thing that runs this extraction: a single-model service, or a router
    over a saved routing policy's stages.

    ``routing_policy`` names a policy saved via POST /v1/studio/routing-policies
    (the same registry the Benchmark tab picks from -- this is what makes those
    policies USABLE on a real document instead of only evaluable in a
    benchmark). Each stage's profile resolves through the SAME
    ``resolve_profile`` a single-model request uses, so ``store:`` refs,
    load-on-demand 202s and the worker-loopback guard all apply per stage.
    Every stage is resolved UP FRONT: a policy whose escalation target is cold
    fails fast at request time (or fires its load and answers 202), rather than
    mid-route on the document that finally needed it.

    Both return types expose the same ``extract_from_text`` /
    ``extract_from_file`` names, so call sites don't branch on which they got.
    """
    if routing_policy and model_profile:
        raise HTTPException(
            status_code=400,
            detail="'routing_policy' and 'model_profile' are mutually exclusive: a "
            "policy names its model profiles per stage",
        )
    if not routing_policy:
        return ExtractionService(
            await resolve_profile(model_profile), proposer_profile=proposer_profile
        )
    try:
        record = get_routing_policy(routing_policy)
    except RoutingPolicyUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"routing policy {routing_policy!r} not found -- save one via "
            "POST /v1/studio/routing-policies (or pick it in the Studio)",
        )
    policy = RoutingPolicy.model_validate(record["policy"])
    profiles = {stage.name: await resolve_profile(stage.name) for stage in policy.stages}
    return build_extraction_router(policy, profiles)


def _finalize_outcome(
    outcome: ExtractionResponse | RoutingResult, *, routing_policy: str | None
) -> ExtractionResponse:
    """A route's outcome as an ExtractionResponse. A RoutingResult can only
    have come from a router, which is only built when ``routing_policy`` was
    given -- so the policy name is guaranteed set on that branch; assert the
    invariant rather than let it be a silent ``None`` in the audit."""
    if not isinstance(outcome, RoutingResult):
        return outcome
    assert routing_policy is not None, "a RoutingResult implies a routing_policy"
    return _finalize_routed(outcome, routing_policy=routing_policy)


def _finalize_routed(result: RoutingResult, *, routing_policy: str) -> ExtractionResponse:
    """Unwrap a router's result into the ExtractionResponse the live routes
    return, carrying the audit in the response's ``routing`` field.

    A router can legitimately produce NO response (every stage errored, or the
    budget ran out before any stage answered) -- that's a 502 with the
    terminal reason, not a 500. The audit is shaped by ``live_routing_audit``
    (per-stage ``output`` stripped, policy name added) -- the same helper the
    Studio worker path uses, so both surfaces return the identical shape.
    """
    if result.response is None:
        raise HTTPException(
            status_code=502,
            detail=(
                f"routing policy {routing_policy!r} produced no extraction: "
                f"{result.audit.terminal_reason} "
                f"(decision={result.audit.terminal_decision.value}, "
                f"attempts={result.audit.attempts})"
            ),
        )
    return result.response.model_copy(
        update={"routing": live_routing_audit(result, policy_name=routing_policy)}
    )


def validate_text_request(payload: ExtractTextRequest) -> None:
    if payload.text is not None and len(payload.text) > settings.max_text_chars:
        raise HTTPException(status_code=413, detail="Text content exceeds configured limit")
    blocks = payload.ocr_blocks or []
    if len(blocks) > settings.max_ocr_blocks:
        raise HTTPException(status_code=413, detail="OCR block count exceeds configured limit")
    if any(len(block.text) > settings.max_ocr_block_chars for block in blocks):
        raise HTTPException(status_code=413, detail="An OCR block exceeds configured limit")
    if sum(len(block.text) for block in blocks) > settings.max_text_chars:
        raise HTTPException(status_code=413, detail="OCR text exceeds configured limit")
    if len(payload.metadata) > settings.max_metadata_entries:
        raise HTTPException(status_code=413, detail="Metadata entry count exceeds configured limit")
    if any(len(key) > 128 or len(value) > 2_000 for key, value in payload.metadata.items()):
        raise HTTPException(
            status_code=413, detail="Metadata key or value exceeds configured limit"
        )


def finalize_response(
    response: ExtractionResponse, *, tenant_id: str, api_key_id: str | None = None
) -> ExtractionResponse:
    record_extraction(response, tenant_id=tenant_id)
    # Usage ledger (GET /v1/studio/usage): the one seam both extract routes
    # funnel through with the full response in hand — model latency, token
    # usage, and the RESOLVED profile name. Success-only by construction (an
    # errored extraction raises before reaching here); best-effort, never
    # raises. Chat/embed/rerank record their own rows in chat_api.py.
    usage_store.record_usage(
        deployment=response.model_profile,
        surface="extract",
        tenant_id=tenant_id,
        latency_ms=response.latency_ms,
        prompt_tokens=response.usage.prompt_tokens if response.usage else None,
        completion_tokens=response.usage.completion_tokens if response.usage else None,
        status="ok",
        api_key_id=api_key_id,
    )
    # PR-4 recency (review fix): the direct API extract endpoints serve
    # traffic too, so they must stamp last_served like the worker path — or a
    # deployment driven only through this surface reads as idle forever and
    # becomes the first idle-TTL/LRU eviction victim mid-use. Best-effort,
    # sidecar-only (never deployments.json); the api mounts the shared
    # serving-state volume. `model_profile` is the resolved profile's honest
    # name (a deployment name, or `store:<name>` — the helper strips it).
    recency.stamp_served_profile(response.model_profile)
    if not settings.response_redaction_fields:
        return response
    return response.model_copy(
        update={"result": redact_fields(response.result, settings.response_redaction_fields)}
    )


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict[str, str]:
    return {"status": "ready"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_metrics(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/capabilities")
def capabilities(_tenant: TenantDependency) -> dict[str, Any]:
    """What this deployment accepts, as it is actually configured.

    A consumer otherwise has to hard-code the upload allowlist and the limits,
    and a copy is wrong the moment an operator changes one: every value here
    comes from settings, which are per-deployment. Read-only, and deliberately
    nothing about models, keys or paths.
    """
    settings = get_settings()
    return {
        "upload": {
            "max_bytes": settings.max_upload_bytes,
            "max_request_body_bytes": settings.max_request_body_mb * 1024 * 1024,
            "allowed_mime_types": sorted(settings.allowed_mime_types),
        },
        "text": {
            "max_chars": settings.max_text_chars,
            "max_ocr_blocks": settings.max_ocr_blocks,
            "max_ocr_block_chars": settings.max_ocr_block_chars,
        },
        "metadata": {"max_entries": settings.max_metadata_entries},
        "ocr_backends": available_ocr_backends(),
    }


@app.get("/v1/schemas")
def list_schemas(_tenant: TenantDependency) -> dict[str, list[str]]:
    return {"schemas": sorted(SCHEMA_REGISTRY)}


@app.get("/v1/schemas/{schema_name}")
def get_schema(schema_name: str, _tenant: TenantDependency) -> dict[str, Any]:
    try:
        return schema_json(schema_name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/v1/extract/text", response_model=ExtractionResponse)
async def extract_text(
    payload: ExtractTextRequest,
    tenant: TenantDependency,
) -> ExtractionResponse:
    validate_text_request(payload)
    proposer_profile = (
        await resolve_profile(payload.schema_proposer_profile)
        if payload.schema_proposer_profile
        else None
    )
    executor = await resolve_extraction_executor(
        model_profile=payload.model_profile,
        routing_policy=payload.routing_policy,
        proposer_profile=proposer_profile,
    )
    outcome = await executor.extract_from_text(
        text=payload.text,
        ocr_blocks=payload.ocr_blocks,
        schema_name=payload.schema_name,
        schema_mode=payload.schema_mode,
        dynamic_schema=payload.dynamic_schema,
        language=payload.language,
        document_hash=payload.document_hash
        or (hash_bytes(payload.text.encode("utf-8")) if payload.text else None),
        metadata=payload.metadata,
    )
    response = _finalize_outcome(outcome, routing_policy=payload.routing_policy)
    return finalize_response(
        response, tenant_id=tenant.tenant_id, api_key_id=tenant.api_key_id
    )


@app.post("/v1/extract/file", response_model=ExtractionResponse)
async def extract_file(
    request: Request,
    file: Annotated[UploadFile, File()],
    tenant: TenantDependency,
    schema_name: Annotated[str, Form()] = "invoice",
    model_profile: Annotated[str | None, Form()] = None,
    routing_policy: Annotated[str | None, Form()] = None,
    ocr_backend: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
) -> ExtractionResponse:
    body, suffix, detected_mime = await read_validated_upload(
        file,
        max_bytes=settings.max_upload_bytes,
        allowed_mime_types=settings.allowed_mime_types,
    )

    executor = await resolve_extraction_executor(
        model_profile=model_profile, routing_policy=routing_policy
    )
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(body)
        tmp_path = Path(tmp.name)
    try:
        outcome = await executor.extract_from_file(
            path=tmp_path,
            ocr_backend_name=ocr_backend or settings.default_ocr_backend,
            schema_name=schema_name,
            language=language,
            metadata={
                "filename": file.filename or "unknown",
                "client": request.client.host if request.client else "unknown",
                "content_type": detected_mime,
            },
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    response = _finalize_outcome(outcome, routing_policy=routing_policy)
    return finalize_response(
        response, tenant_id=tenant.tenant_id, api_key_id=tenant.api_key_id
    )


class ExtractStreamRequest(BaseModel):
    """Body of ``POST /v1/extract/stream`` (#397) — same fields the
    Playground already builds for ``POST /v1/studio/extract`` (Inngest), so
    the frontend swaps one URL for the other with no payload change."""

    text: str | None = None
    content_b64: str | None = None
    filename: str | None = None
    schema_name: str = "invoice"
    dynamic_schema_name: str | None = None
    deployment: str | None = None
    model_profile: str | None = None
    routing_policy: str | None = None
    ocr_backend: str | None = None
    language: str | None = None
    parallel_extraction: bool = False
    # Replaces the deployment's response_format_style for this run only, so two
    # styles can be compared on one document without redeploying.
    response_format_style: str | None = None


_SSE_KEEPALIVE_SECONDS = 10.0


@app.post("/v1/extract/stream")
async def extract_stream(payload: ExtractStreamRequest, tenant: TenantDependency) -> Response:
    """SSE counterpart to ``/v1/extract/text`` + ``/v1/extract/file`` for the
    Playground ONLY (#397) — resolves and runs a direct (non-Inngest)
    extraction exactly like those two routes, except the model call itself
    streams: ``{"type": "delta", "text": ...}`` frames arrive as the raw
    model output streams in (RAW, pre-normalization text — a live preview,
    never something to parse as the result), a ``{"type": "reset"}`` frame
    clears the buffer when ``chat_json`` abandons an attempt and retries
    (response-format downgrade or a gateway-level transient retry), and
    exactly one ``{"type": "result", "result": <ExtractionResponse>}`` frame
    carries the same post-processed, redacted, audited response
    ``/v1/extract/text``/``/v1/extract/file`` return — NuExtract
    normalization, schema rehydration, and grounding all still run after the
    stream ends; the frontend must render that event, never its own
    accumulated deltas, as the actual result. A routed extraction
    (``routing_policy``) has no per-model streaming hook to thread through a
    multi-stage router, so it runs blocking like the sync routes and skips
    straight to the ``result`` frame — still additive, just without a live
    preview for that one path. Terminated by ``data: [DONE]\\n\\n``, the
    same convention every other SSE surface here uses.

    A cold/evicted deployment auto-reloads and answers a plain HTTP 202
    (``_resolve_or_error``, same behavior ``/v1/chat/completions`` already
    gives the Playground's Chat/Vision pickers for a bare deployment name) —
    resolved BEFORE the stream starts, so that's an ordinary HTTP response,
    not an SSE frame.
    """
    if not payload.text and not payload.content_b64:
        raise HTTPException(status_code=422, detail="Provide either 'text' or 'content_b64'")
    if payload.text is not None and len(payload.text) > settings.max_text_chars:
        raise HTTPException(status_code=413, detail="Text content exceeds configured limit")
    if payload.routing_policy and (payload.model_profile or payload.deployment):
        raise HTTPException(
            status_code=400,
            detail="'routing_policy' is mutually exclusive with 'model_profile'/"
            "'deployment': a policy names its model profiles per stage",
        )
    style_override = (payload.response_format_style or "").strip() or None
    if payload.routing_policy and style_override:
        raise HTTPException(
            status_code=400,
            detail="'response_format_style' overrides one deployment's style; "
            "a routing policy runs each stage with its own",
        )

    schema_name = payload.schema_name
    schema_mode = "static"
    dynamic_schema: dict[str, Any] | None = None
    if payload.dynamic_schema_name:
        from docie_bench.studio.dynamic_schemas import get_dynamic_schema

        saved = get_dynamic_schema(payload.dynamic_schema_name)
        if saved is None:
            raise HTTPException(
                status_code=404,
                detail=f"dynamic schema {payload.dynamic_schema_name!r} not found",
            )
        schema_mode = "dynamic"
        dynamic_schema = saved["spec"]
        schema_name = payload.dynamic_schema_name

    content: bytes | None = None
    suffix = ".pdf"
    if payload.content_b64:
        import base64
        import binascii

        try:
            content = base64.b64decode(payload.content_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"invalid base64 content: {exc}") from exc
        suffix = Path(payload.filename or "document.pdf").suffix or ".pdf"

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def on_delta(text: str) -> None:
        queue.put_nowait({"type": "delta", "text": text})

    def on_reset() -> None:
        queue.put_nowait({"type": "reset"})

    if payload.routing_policy:
        executor: ExtractionService | ExtractionRouter = await resolve_extraction_executor(
            model_profile=None, routing_policy=payload.routing_policy
        )
    else:
        resolved = await _resolve_or_error(payload.deployment or payload.model_profile or "")
        if isinstance(resolved, JSONResponse):
            return resolved
        if style_override:
            resolved = replace(resolved, response_format_style=style_override)
        executor = ExtractionService(
            resolved,
            on_delta=None if payload.parallel_extraction else on_delta,
            on_reset=None if payload.parallel_extraction else on_reset,
        )

    async def drive() -> None:
        error: dict[str, Any] | None = None
        try:
            queue.put_nowait({"type": "phase", "phase": "processing"})
            if payload.text is not None:
                outcome = await executor.extract_from_text(
                    text=payload.text,
                    ocr_blocks=None,
                    schema_name=schema_name,
                    schema_mode=schema_mode,
                    dynamic_schema=dynamic_schema,
                    language=payload.language,
                    document_hash=hash_bytes(payload.text.encode("utf-8")),
                    metadata={"source": "playground_stream"},
                    parallel_extraction=payload.parallel_extraction,
                )
            else:
                assert content is not None
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(content)
                    tmp_path = Path(tmp.name)
                try:
                    outcome = await executor.extract_from_file(
                        path=tmp_path,
                        ocr_backend_name=payload.ocr_backend or settings.default_ocr_backend,
                        schema_name=schema_name,
                        schema_mode=schema_mode,
                        dynamic_schema=dynamic_schema,
                        language=payload.language,
                        metadata={
                            "source": "playground_stream",
                            "filename": payload.filename or "document",
                        },
                        parallel_extraction=payload.parallel_extraction,
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
            response = _finalize_outcome(outcome, routing_policy=payload.routing_policy)
            response = finalize_response(
                response, tenant_id=tenant.tenant_id, api_key_id=tenant.api_key_id
            )
            queue.put_nowait({"type": "result", "result": response.model_dump(mode="json")})
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            error = error_payload(detail, "extraction_error", code=str(exc.status_code))
        except Exception as exc:  # noqa: BLE001 - must reach the client as an error frame
            error = error_payload(str(exc), "internal_error")
        finally:
            if error is not None:
                queue.put_nowait({"type": "error", "error": error})
            queue.put_nowait(None)

    return queue_stream(queue, drive, keepalive_seconds=_SSE_KEEPALIVE_SECONDS)


@app.post("/v1/benchmarks/run")
async def run_benchmark_endpoint(
    payload: BenchmarkRunRequest,
    _tenant: TenantDependency,
) -> dict[str, str]:
    if not settings.enable_benchmark_api:
        raise HTTPException(status_code=404, detail="Benchmark API is disabled")
    # Production benchmark runs should normally use the CLI.
    from docie_bench.benchmark.runner import run_benchmark

    result = await run_benchmark(
        dataset_path=payload.dataset,
        models_config_path=Path(payload.models_config),
        model_profile=payload.model_profile,
        output_dir=Path(payload.output_dir) if payload.output_dir else None,
        concurrency=payload.concurrency,
        split=payload.split,
    )
    return {"run_dir": str(result.run_dir), "metrics_path": str(result.metrics_path)}


def _review_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ReviewNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ReviewConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, ReviewValidationError):
        return HTTPException(status_code=422, detail=str(exc))
    raise exc


def _agent_run_scope(tenant: TenantContext) -> str | None:
    """The tenant a caller's agent-run reviews are limited to; None: all."""
    return None if sees_all_tenants(tenant) else tenant.tenant_id


def _guard_review(task_id: int, tenant: TenantContext) -> None:
    """404 for a client key reaching another tenant's agent-run review, as
    /v1/studio/agent-runs/{id} does for the run itself."""
    scope = _agent_run_scope(tenant)
    if scope is None:
        return
    kind, owner = review_owner(task_id)
    if kind == "agent_run" and owner != scope:
        raise ReviewNotFoundError(f"Review task {task_id} was not found")


@app.post("/v1/reviews", response_model=ReviewTaskView | None)
def create_review(
    payload: ReviewTaskCreate, _tenant: TenantDependency, force: bool = Query(default=False)
) -> ReviewTaskView | None:
    blocks = payload.ocr_blocks or []
    if len(blocks) > settings.max_ocr_blocks:
        raise HTTPException(status_code=413, detail="OCR block count exceeds configured limit")
    if any(len(block.text) > settings.max_ocr_block_chars for block in blocks):
        raise HTTPException(status_code=413, detail="An OCR block exceeds configured limit")
    try:
        task = enqueue_review(payload, force=force)
        if task:
            REVIEW_ACTIONS.labels("enqueued").inc()
        return task
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.get("/v1/reviews", response_model=list[ReviewTaskView])
def review_queue(
    tenant: TenantDependency,
    status: ReviewStatus | None = None,
    reviewer_id: str | None = None,
    # Defaults to extraction so existing API clients keep seeing documents only.
    kind: Literal["extraction", "agent_run", "all"] = "extraction",
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[ReviewTaskView]:
    try:
        return list_reviews(
            status=status,
            reviewer_id=reviewer_id,
            kind=None if kind == "all" else kind,
            limit=limit,
            agent_run_tenant=_agent_run_scope(tenant),
        )
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.get("/v1/reviews/metrics", response_model=ReviewMetricsView)
def get_review_metrics(_tenant: TenantDependency) -> ReviewMetricsView:
    try:
        result = review_metrics()
        for review_status, count in result.queue_depth.items():
            REVIEW_QUEUE_DEPTH.labels(review_status).set(count)
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/exports", response_model=AnnotationExportView)
def export_review_annotations(
    payload: AnnotationExportRequest, _tenant: TenantDependency
) -> AnnotationExportView:
    try:
        result = export_annotations(
            version=payload.version,
            split=payload.split,
            output_root=settings.annotation_export_dir,
            task_ids=payload.task_ids,
        )
        REVIEW_ACTIONS.labels("exported").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.get("/v1/reviews/{task_id}", response_model=ReviewTaskView)
def review_detail(task_id: int, tenant: TenantDependency) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        return get_review(task_id)
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.get("/v1/reviews/{task_id}/evidence", response_model=ReviewEvidenceView)
def review_evidence(task_id: int, tenant: TenantDependency) -> ReviewEvidenceView:
    try:
        _guard_review(task_id, tenant)
        return get_review_evidence(task_id)
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/{task_id}/claim", response_model=ReviewTaskView)
def claim_review_task(
    task_id: int, payload: ClaimRequest, tenant: TenantDependency
) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        result = claim_review(
            task_id,
            reviewer_id=tenant.tenant_id,  # B2: provenance = authenticated principal
            expected_version=payload.expected_version,
            lease_seconds=payload.lease_seconds or settings.review_claim_lease_seconds,
        )
        REVIEW_ACTIONS.labels("claimed").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/{task_id}/release", response_model=ReviewTaskView)
def release_review_task(
    task_id: int, payload: ReleaseRequest, tenant: TenantDependency
) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        result = release_review(
            task_id,
            reviewer_id=tenant.tenant_id,  # B2
            expected_version=payload.expected_version,
            comment=payload.comment,
        )
        REVIEW_ACTIONS.labels("released").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/{task_id}/correct", response_model=ReviewTaskView)
def correct_review_task(
    task_id: int, payload: CorrectionRequest, tenant: TenantDependency
) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        result = correct_review(
            task_id,
            reviewer_id=tenant.tenant_id,  # B2
            expected_version=payload.expected_version,
            corrections=payload.corrections,
            comment=payload.comment,
        )
        REVIEW_ACTIONS.labels("corrected").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/{task_id}/approve", response_model=ReviewTaskView)
def approve_review_task(
    task_id: int, payload: DecisionRequest, tenant: TenantDependency
) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        result = decide_review(
            task_id,
            reviewer_id=tenant.tenant_id,  # B2
            expected_version=payload.expected_version,
            decision=ReviewStatus.APPROVED,
            comment=payload.comment,
        )
        REVIEW_ACTIONS.labels("approved").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


@app.post("/v1/reviews/{task_id}/reject", response_model=ReviewTaskView)
def reject_review_task(
    task_id: int, payload: DecisionRequest, tenant: TenantDependency
) -> ReviewTaskView:
    try:
        _guard_review(task_id, tenant)
        result = decide_review(
            task_id,
            reviewer_id=tenant.tenant_id,  # B2
            expected_version=payload.expected_version,
            decision=ReviewStatus.REJECTED,
            comment=payload.comment,
        )
        REVIEW_ACTIONS.labels("rejected").inc()
        return result
    except Exception as exc:
        raise _review_http_error(exc) from exc


class StudioSessionRequest(BaseModel):
    """Body of ``POST /v1/auth/session`` -- the company refresh token."""

    refreshToken: str = Field(min_length=1, max_length=4096)  # noqa: N815 - auth server's name


@app.post("/v1/auth/session")
async def studio_session_exchange(
    payload: StudioSessionRequest, request: Request
) -> dict[str, Any]:
    """Exchange a proven company session for Studio backend access.

    DELIBERATELY UNAUTHENTICATED: this is the endpoint that establishes
    authentication, so it cannot require it. What it requires instead is proof
    that the caller holds a live company session, and the proof is that the
    company auth server accepts their refresh token -- see
    ``docie_bench.studio_session`` for why that is the oracle used rather than
    verifying the access token (no JWKS, no introspection endpoint, and a
    shared HS256 secret would let this service forge a token for any employee).

    Mounted outside the ``tenant_guard`` routers on purpose, and NOT under
    ``/v1/studio`` -- that prefix is the authenticated Studio router, and a
    string-prefix match on it would both sweep this route into that router's
    pinned inventory and invite a later refactor to apply its dependency here.

    The rotated company pair is returned to the caller because the auth server
    rotates refresh tokens: keeping the superseded one would sign the user out
    on their next renewal. Neither token is stored here.
    """
    client_host = request.client.host if request.client else None
    manager = get_quota_manager()
    # Bound it with the anonymous budget. An unauthenticated endpoint that
    # makes an outbound call is a free amplifier otherwise, and the
    # auth-failure bucket does not apply because this is not a key check.
    # One context, used for both acquire and release: the concurrency slot is
    # keyed by tenant_id, so two separately-built contexts would work today but
    # leak a slot the moment the key derivation drifts between them.
    anonymous = TenantContext(
        tenant_id=f"anon:{client_host}" if client_host else "anonymous",
        authenticated=False,
    )
    manager.acquire(anonymous, quota="request")
    try:
        if not session_exchange_configured():
            raise HTTPException(
                status_code=503,
                detail=(
                    "Studio session exchange is not configured; set "
                    "STUDIO_SESSION_SECRET and COMPANY_AUTH_BASE_URL"
                ),
            )
        base = settings.company_auth_base_url.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                upstream = await client.post(
                    f"{base}/auth/refresh",
                    json={"refreshToken": payload.refreshToken},
                    headers={"Content-Type": "application/json"},
                )
        except httpx.HTTPError as exc:
            # The company auth server is the authority here; if it cannot be
            # reached we must not guess, and must not fall back to granting
            # access.
            raise HTTPException(
                status_code=502, detail="Company auth server unreachable"
            ) from exc
        if upstream.status_code >= 400:
            logger.warning(
                "studio session exchange rejected",
                extra={"docie_client_host": client_host or "unknown"},
            )
            raise HTTPException(status_code=401, detail="Company session is not valid")
        try:
            pair = upstream.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=502, detail="Company auth server returned a non-JSON response"
            ) from exc
        access_token = pair.get("accessToken")
        rotated_refresh = pair.get("refreshToken")
        if not isinstance(access_token, str) or not isinstance(rotated_refresh, str):
            raise HTTPException(
                status_code=502, detail="Company auth server returned no token pair"
            )
        login = _login_from_access_token(access_token)
        if login is None:
            raise HTTPException(
                status_code=502,
                detail="Could not read a login from the company access token",
            )
        # Bounded by the company token's own remaining life: Studio access must
        # not outlive the session that proved it.
        ttl = studio_session_ttl_for(pair.get("expiresIn"))
        return {
            "studioToken": mint_studio_session(login, ttl_seconds=ttl),
            "expiresIn": ttl,
            "login": login,
            # Rotated by the auth server -- the browser must replace its copy.
            "accessToken": access_token,
            "refreshToken": rotated_refresh,
            "expiresInCompany": pair.get("expiresIn"),
        }
    finally:
        manager.release(anonymous)


def _login_from_access_token(token: str) -> str | None:
    """The login/subject claim, read WITHOUT verifying the signature.

    Safe only because the signature is not what authorizes anything here: the
    caller was already proven to hold a live company session by the refresh
    exchange above, and this token is the one the auth server just minted for
    them. The claim is used as a tenant label, never as a permission.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except (ValueError, TypeError):
        return None
    for field in ("login", "sub", "username", "preferred_username", "email"):
        value = claims.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()[:128]
    return None
