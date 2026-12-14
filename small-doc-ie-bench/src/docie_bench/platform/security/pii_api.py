"""PII detection routes: supported entities, guard models, detect."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator

from docie_bench.platform.security import detection
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.platform.security.detection import DetectionError, PiiSpan

router = APIRouter(prefix="/v1/security", tags=["AI Security"])

MAX_TEXTS = 64
GUARD_CONCURRENCY = 6
AnalyzerId = Literal["regex", "model"]


class EntityTypeView(BaseModel):
    type: str
    description: str


class AnalyzerView(BaseModel):
    id: AnalyzerId
    label: str
    types: list[EntityTypeView]


class EntitiesResponse(BaseModel):
    analyzers: list[AnalyzerView]


class GuardModelView(BaseModel):
    name: str
    model: str


class GuardModelsResponse(BaseModel):
    models: list[GuardModelView]
    reason: str | None = None


def _default_analyzers() -> list[AnalyzerId]:
    return ["regex"]


class DetectRequest(BaseModel):
    text: str | None = None
    texts: list[str] | None = Field(default=None, max_length=MAX_TEXTS)
    entity_types: list[str] | None = None
    analyzers: list[AnalyzerId] = Field(default_factory=_default_analyzers, min_length=1)
    model: str | None = None
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _one_input(self) -> DetectRequest:
        if (self.text is None) == (self.texts is None):
            raise ValueError("give exactly one of 'text' or 'texts'")
        if "model" in self.analyzers and not self.model:
            raise ValueError("the 'model' analyzer needs 'model' (a deployed encoder)")
        return self


class TextResult(BaseModel):
    index: int
    spans: list[PiiSpan]
    counts: dict[str, int]


class DetectResponse(BaseModel):
    results: list[TextResult]
    counts: dict[str, int]
    analyzers: list[str]
    model: str | None
    latency_ms: float


def guard_transport() -> httpx.AsyncBaseTransport | None:
    """Transport for guard calls (a dependency so tests can mock the encoder)."""
    return None


@router.get("/pii/entities", response_model=EntitiesResponse)
def pii_entities() -> EntitiesResponse:
    model_types = dict(detection.MODEL_LABELS.values())
    return EntitiesResponse(
        analyzers=[
            AnalyzerView(
                id="regex",
                label="Pattern rules",
                types=[
                    EntityTypeView(type=t, description=d)
                    for t, d in detection.REGEX_TYPES.items()
                ],
            ),
            AnalyzerView(
                id="model",
                label="Encoder model",
                types=[EntityTypeView(type=t, description=d) for t, d in model_types.items()],
            ),
        ]
    )


@router.get("/pii/models", response_model=GuardModelsResponse)
def pii_models() -> GuardModelsResponse:
    try:
        models = detection.list_guard_models()
    except Exception as exc:  # serving state unreadable is a reason, not a 500
        return GuardModelsResponse(models=[], reason=f"serving state unavailable: {exc}")
    reason = None if models else "No encoder model is deployed."
    return GuardModelsResponse(models=[GuardModelView(**m) for m in models], reason=reason)


@router.post("/pii/detect", response_model=DetectResponse)
async def pii_detect(
    req: DetectRequest,
    transport: Annotated[httpx.AsyncBaseTransport | None, Depends(guard_transport)],
    audit: AuditDependency,
) -> DetectResponse:
    texts = [req.text] if req.text is not None else list(req.texts or [])
    use_model = "model" in req.analyzers
    input_chars = sum(len(text) for text in texts)
    started = time.perf_counter()
    try:
        guard = detection.resolve_guard(req.model) if use_model and req.model else None
        gate = asyncio.Semaphore(GUARD_CONCURRENCY)

        async def one(text: str) -> list[PiiSpan]:
            async with gate:
                return await detection.detect_async(
                    text,
                    entity_types=req.entity_types,
                    analyzers=req.analyzers,
                    guard_model=guard,
                    min_score=req.min_score,
                    transport=transport,
                )

        per_text = await asyncio.gather(*(one(text) for text in texts))
    except DetectionError as exc:
        audit(
            "pii.detect",
            "error",
            latency_ms=(time.perf_counter() - started) * 1000,
            input_chars=input_chars,
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    total: Counter[str] = Counter()
    results = []
    for index, spans in enumerate(per_text):
        counts = Counter(s.type for s in spans)
        total.update(counts)
        results.append(TextResult(index=index, spans=spans, counts=dict(sorted(counts.items()))))
    audit(
        "pii.detect",
        "flagged" if total else "allowed",
        entity_counts=dict(total),
        latency_ms=latency_ms,
        input_chars=input_chars,
    )
    return DetectResponse(
        results=results,
        counts=dict(sorted(total.items())),
        analyzers=list(req.analyzers),
        model=req.model if use_model else None,
        latency_ms=latency_ms,
    )
