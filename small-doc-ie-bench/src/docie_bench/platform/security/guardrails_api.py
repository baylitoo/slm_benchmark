"""POST /v1/security/guardrails/check: prompt injection and unsafe content."""

from __future__ import annotations

import time

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from docie_bench.platform import deployments
from docie_bench.platform.security import guardrails
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.platform.security.guardrail_models import GUARDRAIL_MODELS, GuardrailModel
from docie_bench.platform.security.guardrails import CHECK_IDS, CHECKS, CheckId, Verdict
from docie_bench.serving.placement_resolver import PlacementError
from docie_bench.serving.profile_resolver import (
    ProfileResolutionError,
    resolve_extraction_profile,
)

router = APIRouter(prefix="/v1/security", tags=["AI Security"])

_http_client: httpx.AsyncClient | None = None
_transport_override: httpx.AsyncBaseTransport | None = None


def _client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(transport=_transport_override)
    return _http_client


def configure_http_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Test seam: route classifier calls through ``transport`` (None resets)."""
    global _http_client, _transport_override
    _transport_override = transport
    _http_client = None


class Thresholds(BaseModel):
    flag: float = Field(ge=0.0, le=1.0)
    block: float = Field(ge=0.0, le=1.0)


class CheckView(BaseModel):
    id: CheckId
    name: str
    description: str
    layers: list[str]
    default_thresholds: Thresholds


class GuardrailRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    checks: list[CheckId] | None = None
    model: str | None = Field(
        default=None,
        description="Classifier encoder: a deployment, profile or store:<name>.",
    )
    thresholds: dict[CheckId, Thresholds] | None = None
    denylist: list[str] = Field(default_factory=list, max_length=500)


class CheckResultView(BaseModel):
    check: CheckId
    verdict: Verdict
    score: float
    reasons: list[str]
    layers: list[str]


class ModelUse(BaseModel):
    name: str
    used: bool
    error: str | None = None


class GuardrailResponse(BaseModel):
    verdict: Verdict
    checks: list[CheckResultView]
    latency_ms: float
    model: ModelUse | None = None


@router.get("/guardrails/checks", response_model=list[CheckView])
def list_checks() -> list[CheckView]:
    return [
        CheckView(
            id=info.id,
            name=info.name,
            description=info.description,
            layers=["heuristic", "model"] if info.id in guardrails.MODEL_CHECKS else ["heuristic"],
            default_thresholds=Thresholds(flag=info.flag, block=info.block),
        )
        for info in CHECKS.values()
    ]


def _key(value: str) -> str:
    return "".join(c for c in value.lower() if c.isalnum())


@router.get("/guardrails/models", response_model=list[GuardrailModel])
def list_models() -> list[GuardrailModel]:
    """The recommended models, each with the live deployments serving it, then
    every other live classifier deployment (``status: deployed``)."""
    try:
        live = deployments.classifier_deployments()
    except Exception:  # noqa: BLE001 - serving state unreadable: catalog only
        live = []
    catalog = [model.model_copy(deep=True) for model in GUARDRAIL_MODELS]
    extra: list[GuardrailModel] = []
    for deployment in live:
        names = _key(deployment["name"]) + " " + _key(deployment["alias"])
        match = next(
            (m for m in catalog if _key(m.hf_repo.rsplit("/", 1)[-1]) in names), None
        )
        if match is not None:
            match.deployments.append(deployment["name"])
            continue
        label_map = guardrails.label_map_for(
            deployment["name"],
            deployment["alias"],
            kind="gliclass" if deployment["kind"] == "gliclass" else None,
        )
        extra.append(
            GuardrailModel(
                name=deployment["name"],
                hf_repo=deployment["alias"],
                task="text-classification",
                checks=sorted(label_map.covers),
                params="",
                license="",
                languages=[],
                serving="sequence_classifier",
                status="deployed",
                deployments=[deployment["name"]],
                note="Live classifier deployment.",
            )
        )
    return [*catalog, *extra]


@router.post("/guardrails/check", response_model=GuardrailResponse)
async def check(request: GuardrailRequest, audit: AuditDependency) -> GuardrailResponse:
    """Run the requested checks; the worst per-check verdict is the overall one.

    A classifier that cannot be reached degrades to the heuristic layer and is
    reported in ``model.error`` rather than failing the request.
    """
    started = time.perf_counter()
    checks = list(dict.fromkeys(request.checks)) if request.checks else list(CHECK_IDS)
    results = guardrails.heuristic_checks(request.text, checks, denylist=request.denylist)

    model_use: ModelUse | None = None
    if request.model and guardrails.MODEL_CHECKS & set(checks):
        model_use = ModelUse(name=request.model, used=False)
        try:
            profile = resolve_extraction_profile(model_profile=request.model)
            signals = await guardrails.classify_with_model(
                request.text,
                profile=profile,
                http_client=_client(),
                checks=checks,
                kind=deployments.classifier_kind_for(request.model, model=profile.model),
            )
        except (ProfileResolutionError, PlacementError, guardrails.GuardrailModelError) as exc:
            model_use.error = str(exc)
        else:
            guardrails.merge_model(results, signals)
            model_use.used = True

    thresholds: dict[str, dict[str, float]] = {
        name: {"flag": value.flag, "block": value.block}
        for name, value in (request.thresholds or {}).items()
    }
    verdict = guardrails.apply_thresholds(results, thresholds)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    # Check ids that fired, never the matched text.
    audit(
        "guardrails.check",
        verdict,
        entity_counts={r.check.upper(): 1 for r in results.values() if r.verdict != "allow"},
        latency_ms=latency_ms,
        input_chars=len(request.text),
    )
    return GuardrailResponse(
        verdict=verdict,
        checks=[
            CheckResultView(
                check=r.check,
                verdict=r.verdict,
                score=r.score,
                reasons=r.reasons,
                layers=r.layers,
            )
            for r in results.values()
        ],
        latency_ms=latency_ms,
        model=model_use,
    )
