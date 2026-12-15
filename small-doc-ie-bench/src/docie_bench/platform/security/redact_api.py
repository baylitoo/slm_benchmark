"""POST /v1/security/redact/pdf: visual PII redaction on PDFs."""

from __future__ import annotations

import asyncio
import base64
import binascii
import time
from collections import Counter
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from docie_bench.agents.guard import GuardAnalysisError
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import detection, redaction
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.platform.security.redaction import RedactionBox, RedactionReport

router = APIRouter(prefix="/v1/security", tags=["AI Security"])

Analyzer = Literal["regex", "model"]

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 50


class RedactPdfRequest(BaseModel):
    content_b64: str = Field(description="The PDF, base64-encoded.")
    filename: str = "document.pdf"
    entity_types: list[str] | None = Field(
        default=None,
        description="Types to redact (EMAIL, IBAN, PHONE, ... or model labels like PERSON). "
        "Omit for every built-in type.",
    )
    analyzers: list[Analyzer] = Field(default_factory=lambda: list[Analyzer](["regex"]))
    guard_model: str | None = Field(
        default=None, description="Encoder deployment/profile for the 'model' analyzer."
    )
    guard_threshold: float | None = None
    terms: list[str] = Field(default_factory=list, description="Extra terms to redact.")
    mode: Literal["burn", "preview"] = "preview"
    ocr: bool = Field(default=True, description="OCR pages without a text layer.")


class ApplyRedactionRequest(BaseModel):
    content_b64: str
    filename: str = "document.pdf"
    boxes: list[RedactionBox]


class PagePreview(BaseModel):
    page: int
    width: float
    height: float
    boxes: list[RedactionBox]


class RedactPreviewResponse(BaseModel):
    mode: Literal["preview"] = "preview"
    pages: list[PagePreview]
    report: RedactionReport
    burn_method: redaction.BurnMethod
    unread_pages: list[int] = Field(
        default_factory=list,
        description="Pages with text the reader could not place (rotated or OCR-only): "
        "review them by hand.",
    )


class RedactedPdfResponse(BaseModel):
    mode: Literal["burn"] = "burn"
    filename: str
    pdf_b64: str
    report: RedactionReport


_AUDIT_TYPES = frozenset(
    {
        *detection.REGEX_TYPES,
        *(kind for kind, _ in detection.MODEL_LABELS.values()),
        redaction.CUSTOM_TYPE,
    }
)


def _audit_counts(boxes: list[RedactionBox]) -> dict[str, int]:
    """Box counts per known type. A box type can be caller-supplied text, so
    anything else is counted as ``OTHER``."""
    return dict(Counter(b.type if b.type in _AUDIT_TYPES else "OTHER" for b in boxes))


def _http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


def _decode_pdf(content_b64: str) -> tuple[bytes, int]:
    try:
        raw = base64.b64decode(content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64 content: {exc}") from exc
    if len(raw) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB redaction limit")
    if not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="content is not a PDF")
    try:
        import pdf_inspector

        page_count = int(pdf_inspector.classify_pdf_bytes(raw).page_count)
    except Exception as exc:  # noqa: BLE001 - an unreadable PDF is an input error
        raise HTTPException(status_code=400, detail=f"could not read the PDF: {exc}") from exc
    if page_count > MAX_PAGES:
        raise HTTPException(
            status_code=413, detail=f"PDF has {page_count} pages; the limit is {MAX_PAGES}"
        )
    return raw, page_count


def _resolve_guard(selector: str | None) -> ModelProfile:
    from docie_bench.serving.placement_resolver import PlacementError
    from docie_bench.serving.profile_resolver import (
        ProfileResolutionError,
        resolve_extraction_profile,
    )

    if not selector:
        raise HTTPException(status_code=400, detail="the 'model' analyzer needs guard_model")
    try:
        profile = resolve_extraction_profile(model_profile=selector)
    except ProfileResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PlacementError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if profile.kind != "passthrough":
        raise HTTPException(
            status_code=400, detail=f"guard_model {selector!r} is not an OpenAI-compatible endpoint"
        )
    return profile


async def _burn(raw: bytes, boxes: list[RedactionBox], filename: str) -> RedactedPdfResponse:
    def _work() -> tuple[bytes, redaction.BurnMethod, int]:
        out, method = redaction.burn(raw, boxes)
        return out, method, redaction.residual_words(out, boxes)

    out, method, residual = await asyncio.to_thread(_work)
    if residual:
        # Fail closed: never hand back a PDF whose text survived under a box.
        raise HTTPException(
            status_code=500, detail=f"redaction left {residual} word(s) under the boxes"
        )
    stem = filename.rsplit(".", 1)[0] or "document"
    return RedactedPdfResponse(
        filename=f"{stem}.redacted.pdf",
        pdf_b64=base64.b64encode(out).decode("ascii"),
        report=redaction.build_report(boxes, method=method, residual=residual),
    )


@router.post(
    "/redact/pdf",
    response_model=RedactPreviewResponse | RedactedPdfResponse,
    summary="Detect personal data in a PDF and redact it",
)
async def redact_pdf(
    payload: RedactPdfRequest, audit: AuditDependency
) -> RedactPreviewResponse | RedactedPdfResponse:
    """``mode=preview`` returns the detected boxes per page for review;
    ``mode=burn`` returns the redacted PDF. Content under a box is removed,
    not covered. The report lists types, boxes and counts, never values."""
    started = time.perf_counter()
    seen: dict[str, int] = {}
    with audit.failing("redact.pdf"):
        response, boxes = await _redact_pdf(payload, seen)
    hit = "masked" if payload.mode == "burn" else "flagged"
    audit(
        "redact.pdf",
        hit if boxes else "allowed",
        entity_counts=_audit_counts(boxes),
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=seen.get("chars"),
    )
    return response


async def _redact_pdf(
    payload: RedactPdfRequest, seen: dict[str, int]
) -> tuple[RedactPreviewResponse | RedactedPdfResponse, list[RedactionBox]]:
    raw, _ = _decode_pdf(payload.content_b64)
    guard = _resolve_guard(payload.guard_model) if "model" in payload.analyzers else None
    try:
        pages = await asyncio.to_thread(redaction.read_pages, raw, ocr=payload.ocr)
    except Exception as exc:  # noqa: BLE001 - parser errors are input errors here
        raise HTTPException(status_code=400, detail=f"could not read the PDF: {exc}") from exc
    seen["chars"] = sum(len(p.text) for p in pages)
    try:
        async with _http_client() as client:
            boxes = await redaction.detect(
                pages,
                entity_types=payload.entity_types,
                use_regex="regex" in payload.analyzers,
                guard=guard,
                http_client=client,
                terms=[t for t in payload.terms if t.strip()],
                guard_threshold=payload.guard_threshold,
            )
    except GuardAnalysisError as exc:
        raise HTTPException(status_code=502, detail=exc.message) from exc
    if payload.mode == "burn":
        return await _burn(raw, boxes, payload.filename), boxes
    preview = RedactPreviewResponse(
        pages=[
            PagePreview(
                page=p.page,
                width=p.width,
                height=p.height,
                boxes=[b for b in boxes if b.page == p.page],
            )
            for p in pages
        ],
        report=redaction.build_report(boxes),
        burn_method="redact" if redaction.pymupdf_available() else "rasterize",
        unread_pages=await asyncio.to_thread(redaction.unread_text_pages, raw, pages),
    )
    return preview, boxes


@router.post(
    "/redact/pdf/apply",
    response_model=RedactedPdfResponse,
    summary="Redact a reviewed list of boxes out of a PDF",
)
async def apply_redaction(
    payload: ApplyRedactionRequest, audit: AuditDependency
) -> RedactedPdfResponse:
    """Burn the boxes a reviewer kept (from ``mode=preview``, edited or not)."""
    started = time.perf_counter()
    with audit.failing("redact.pdf.apply"):
        raw, page_count = _decode_pdf(payload.content_b64)
        outside = sorted({b.page for b in payload.boxes if not 1 <= b.page <= page_count})
        if outside:
            raise HTTPException(
                status_code=400, detail=f"boxes reference pages outside the PDF: {outside}"
            )
        response = await _burn(raw, payload.boxes, payload.filename)
    audit(
        "redact.pdf.apply",
        "masked" if payload.boxes else "allowed",
        entity_counts=_audit_counts(payload.boxes),
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    return response
