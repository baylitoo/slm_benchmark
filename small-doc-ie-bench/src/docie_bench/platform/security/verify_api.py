"""POST /v1/security/verify: answer grounding against sources."""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import verification
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.serving.model_store import FAMILIES
from docie_bench.serving.placement_resolver import (
    STORE_PROFILE_PREFIX,
    PlacementNotFoundError,
    PlacementNotReadyError,
)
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
    """Test seam: route model calls through ``transport`` (None resets)."""
    global _http_client, _transport_override
    _transport_override = transport
    _http_client = None


class SourceIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=500_000)


class VerifyRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=50_000)
    sources: list[SourceIn] = Field(min_length=1, max_length=200)
    model: str | None = Field(
        default=None,
        description="Chat deployment used as LLM judge (the reranker when method is nli).",
    )
    nli_model: str | None = Field(
        default=None, description="Reranker / cross-encoder deployment used for the nli check."
    )
    method: Literal["auto", "lexical", "nli", "llm"] = "auto"
    nli_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class EvidenceOut(BaseModel):
    source_id: str
    quote: str
    start: int
    end: int


class ClaimOut(BaseModel):
    index: int
    text: str
    start: int
    end: int
    verdict: Literal["supported", "contradicted", "unsupported"]
    score: float
    method: str
    evidence: list[EvidenceOut]


class VerifyResponse(BaseModel):
    claims: list[ClaimOut]
    grounded_ratio: float
    counts: dict[str, int]
    methods: list[str]
    warnings: list[str] = []


class ExtractionVerifyRequest(BaseModel):
    result: dict[str, Any] | list[Any]
    source_text: str = Field(min_length=1, max_length=500_000)
    match_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class FieldOut(BaseModel):
    path: str
    value: Any
    grounded: bool
    confidence: float
    evidence: list[EvidenceOut]


class ExtractionVerifyResponse(BaseModel):
    fields: list[FieldOut]
    grounded_ratio: float


def _resolve(name: str) -> ModelProfile:
    try:
        return resolve_extraction_profile(model_profile=name)
    except PlacementNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (PlacementNotFoundError, ProfileResolutionError) as exc:
        raise HTTPException(
            status_code=404, detail=str(exc), headers={"X-Docie-Error": "model_not_found"}
        ) from exc


async def reranker_returns_logits(name: str | None) -> bool:
    """Score contract of a reranker deployment: llama-server rerankers return
    raw logits, multi_vector (ColBERT) retrievers a bounded similarity."""
    from docie_bench.inngest.serving_api import list_deployments, list_store

    bare = (name or "").removeprefix(STORE_PROFILE_PREFIX)
    try:
        deployments = await list_deployments()
        store = await list_store()
    except Exception:  # noqa: BLE001 - unknown contract: assume logits
        return True
    alias = bare
    for record in deployments if isinstance(deployments, list) else []:
        spec = (record.get("spec") or {}) if isinstance(record, dict) else {}
        if spec.get("name") == bare:
            alias = str((spec.get("launch") or {}).get("alias") or bare)
            break
    for entry in store if isinstance(store, list) else []:
        if isinstance(entry, dict) and entry.get("name") in (alias, bare):
            contract = FAMILIES.get(str(entry.get("family") or ""))
            return not (contract is not None and contract.multi_vector)
    return True


def _evidence(items: list[verification.Evidence]) -> list[EvidenceOut]:
    return [
        EvidenceOut(source_id=e.source_id, quote=e.quote, start=e.start, end=e.end) for e in items
    ]


@router.post("/verify", response_model=VerifyResponse)
async def verify(payload: VerifyRequest, audit: AuditDependency) -> VerifyResponse:
    """Split ``answer`` into claims and check each against ``sources``."""
    input_chars = len(payload.answer) + sum(len(s.text) for s in payload.sources)
    started = time.perf_counter()
    with audit.failing("verify", input_chars=input_chars):
        response = await _verify(payload)
    audit(
        "verify",
        "allowed" if response.grounded_ratio >= 1.0 else "flagged",
        entity_counts={k.upper(): v for k, v in response.counts.items() if v},
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=input_chars,
    )
    return response


async def _verify(payload: VerifyRequest) -> VerifyResponse:
    judge_name, nli_name = payload.model, payload.nli_model
    if payload.method == "nli":
        # Explicit nli: ``model`` names the reranker when nli_model is absent.
        judge_name, nli_name = None, nli_name or judge_name
        if not nli_name:
            raise HTTPException(
                status_code=400, detail="method 'nli' needs a reranker deployment (nli_model)"
            )
    if payload.method == "llm" and not judge_name:
        raise HTTPException(status_code=400, detail="method 'llm' needs model (a chat deployment)")
    use_models = payload.method != "lexical"
    judge = _resolve(judge_name) if use_models and judge_name else None
    nli = _resolve(nli_name) if use_models and nli_name else None
    try:
        claims, warnings = await verification.verify_answer(
            payload.answer,
            [(s.id, s.text) for s in payload.sources],
            method=payload.method,
            judge=judge,
            nli=nli,
            http_client=_client(),
            nli_threshold=payload.nli_threshold,
            nli_logits=await reranker_returns_logits(nli_name) if nli else True,
        )
    except verification.VerificationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    verdicts: list[str] = [c.verdict for c in claims]
    return VerifyResponse(
        claims=[
            ClaimOut(
                index=c.index,
                text=c.text,
                start=c.start,
                end=c.end,
                verdict=c.verdict,
                score=c.score,
                method=c.method,
                evidence=_evidence(c.evidence),
            )
            for c in claims
        ],
        grounded_ratio=verification.grounded_ratio(verdicts),
        counts={v: verdicts.count(v) for v in ("supported", "contradicted", "unsupported")},
        methods=sorted({c.method for c in claims}),
        warnings=warnings,
    )


@router.post("/verify/extraction", response_model=ExtractionVerifyResponse)
def verify_extraction(
    payload: ExtractionVerifyRequest, audit: AuditDependency
) -> ExtractionVerifyResponse:
    """Ground every extracted value in ``source_text`` (exact, date-aware, fuzzy)."""
    started = time.perf_counter()
    with audit.failing("verify.extraction", input_chars=len(payload.source_text)):
        fields = verification.verify_extraction(
            payload.result, payload.source_text, match_threshold=payload.match_threshold
        )
    grounded = sum(f.grounded for f in fields)
    audit(
        "verify.extraction",
        "allowed" if grounded == len(fields) else "flagged",
        entity_counts={"GROUNDED": grounded, "UNGROUNDED": len(fields) - grounded},
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=len(payload.source_text),
    )
    return ExtractionVerifyResponse(
        fields=[
            FieldOut(
                path=f.path,
                value=f.value,
                grounded=f.grounded,
                confidence=f.confidence,
                evidence=_evidence(f.evidence),
            )
            for f in fields
        ],
        grounded_ratio=round(grounded / len(fields), 4) if fields else 1.0,
    )
