"""POST /v1/documents/classify and /split: document types and bundle splitting."""

from __future__ import annotations

import asyncio
import base64
import binascii
import tempfile
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents.classification import (
    DEFAULT_PRESET,
    MAX_PAGES,
    BackendName,
    ChatClassifier,
    Classifier,
    ClassifierError,
    DocumentText,
    EncoderClassifier,
    LabelScore,
    LabelSpec,
    RulesClassifier,
    TooManyPagesError,
    extract_page_texts,
    preset_labels,
    score_pages,
)
from docie_bench.platform.documents.splitting import (
    MIN_CONFIDENCE,
    PageEvidence,
    PdfWriterUnavailableError,
    Segment,
    split_pdf,
    split_segments,
)

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])

# A domain 404, so the UI shows the detail instead of "route not available".
_DOMAIN_404 = {"X-Docie-Error": "not_found"}


class DocumentInput(BaseModel):
    text: str | None = None
    content_b64: str | None = None
    filename: str | None = None
    labels: list[LabelSpec] | None = Field(
        default=None,
        description="Candidate labels; omitted = the built-in business-documents preset.",
    )
    backend: BackendName = "rules"
    model: str | None = Field(default=None, description="Deployment or profile for encoder/chat.")
    multi_label: bool = False

    @model_validator(mode="after")
    def _check(self) -> DocumentInput:
        if not self.text and not self.content_b64:
            raise ValueError("send either 'text' or 'content_b64' + 'filename'")
        if self.content_b64 and not self.filename:
            raise ValueError(
                "'filename' is required with 'content_b64' (its extension picks the reader)"
            )
        if self.backend != "rules" and not self.model:
            raise ValueError(f"backend {self.backend!r} needs a 'model' (a deployment name)")
        if self.labels is not None:
            names = [label.name.strip().lower() for label in self.labels]
            if len(names) < 2:
                raise ValueError("give at least two labels")
            if len(set(names)) != len(names):
                raise ValueError("label names must be unique")
        return self

    def label_set(self) -> list[LabelSpec]:
        return self.labels if self.labels is not None else preset_labels()


class ClassifyRequest(DocumentInput):
    per_page: bool = False


class PageResult(BaseModel):
    page: int
    labels: list[LabelScore]
    top: str | None
    chars: int


class ClassifyResponse(BaseModel):
    backend: str
    model: str | None
    multi_label: bool
    labels: list[LabelScore]
    top: str | None
    predicted: list[str]
    page_count: int
    pages: list[PageResult] | None = None
    text_source: str
    notes: list[str] = []


class SplitRequest(DocumentInput):
    download: bool = Field(default=False, description="Also return each segment as a PDF (base64).")
    min_confidence: float = Field(default=MIN_CONFIDENCE, ge=0.0, le=1.0)


class SplitSegment(Segment):
    filename: str | None = None
    content_b64: str | None = None


class SplitResponse(BaseModel):
    backend: str
    model: str | None
    page_count: int
    segments: list[SplitSegment]
    pages: list[PageResult]
    text_source: str
    notes: list[str] = []


class LabelPreset(BaseModel):
    id: str
    name: str
    labels: list[LabelSpec]


@router.get("/classify/presets", response_model=list[LabelPreset])
def classify_presets() -> list[LabelPreset]:
    return [LabelPreset(id=DEFAULT_PRESET, name="Business documents", labels=preset_labels())]


@router.post("/classify", response_model=ClassifyResponse)
async def classify_document(payload: ClassifyRequest) -> ClassifyResponse:
    """Score candidate labels for a document, and optionally for each page."""
    labels = payload.label_set()
    doc = await _read(payload)
    text = doc.joined()
    if not text.strip():
        raise HTTPException(status_code=422, detail="no text found in the document, even after OCR")
    async with httpx.AsyncClient() as client:
        classifier = await build_classifier(payload.backend, payload.model, client)
        try:
            scores = await classifier.score(text, labels, multi_label=payload.multi_label)
            page_scores = (
                await score_pages(classifier, doc.pages, labels, multi_label=payload.multi_label)
                if payload.per_page and doc.page_count > 1
                else None
            )
        except ClassifierError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ClassifyResponse(
        backend=classifier.name,
        model=payload.model,
        multi_label=payload.multi_label,
        labels=scores,
        top=scores[0].label if scores and scores[0].score > 0 else None,
        predicted=_predicted(scores, multi_label=payload.multi_label),
        page_count=doc.page_count,
        pages=_page_results(doc, page_scores) if page_scores is not None else None,
        text_source=doc.source,
        notes=doc.notes,
    )


@router.post("/split", response_model=SplitResponse)
async def split_document(payload: SplitRequest) -> SplitResponse:
    """Split a PDF bundle into single documents: page labels + boundary heuristics."""
    if not payload.content_b64 or not (payload.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            status_code=422, detail="split needs a PDF: 'content_b64' + a '.pdf' filename"
        )
    labels = payload.label_set()
    data = _decode(payload.content_b64)
    doc = await _read(payload, data=data)
    async with httpx.AsyncClient() as client:
        classifier = await build_classifier(payload.backend, payload.model, client)
        try:
            page_scores = await score_pages(classifier, doc.pages, labels, multi_label=False)
        except ClassifierError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    evidence = [
        PageEvidence(page=n, text=text, scores=scores)
        for n, (text, scores) in enumerate(zip(doc.pages, page_scores, strict=True), start=1)
    ]
    segments = [
        SplitSegment(**seg.model_dump())
        for seg in split_segments(evidence, labels, min_confidence=payload.min_confidence)
    ]
    notes = list(doc.notes)
    if payload.download:
        try:
            files = await asyncio.to_thread(split_pdf, data, segments)
        except PdfWriterUnavailableError as exc:
            notes.append(str(exc))
        else:
            stem = Path(payload.filename or "bundle.pdf").stem
            for index, (seg, blob) in enumerate(zip(segments, files, strict=True), start=1):
                slug = seg.label.lower().replace(" ", "-")
                seg.filename = f"{stem}-{index:02d}-{slug}-p{seg.start_page}-{seg.end_page}.pdf"
                seg.content_b64 = base64.b64encode(blob).decode("ascii")
    return SplitResponse(
        backend=classifier.name,
        model=payload.model,
        page_count=doc.page_count,
        segments=segments,
        pages=_page_results(doc, page_scores),
        text_source=doc.source,
        notes=notes,
    )


async def build_classifier(
    backend: BackendName, model: str | None, client: httpx.AsyncClient
) -> Classifier:
    if backend == "rules":
        return RulesClassifier()
    assert model is not None
    profile = await asyncio.to_thread(_resolve, model)
    if backend == "encoder":
        return EncoderClassifier(profile=profile, client=client)
    return ChatClassifier(profile=profile, client=client)


def _resolve(model: str) -> ModelProfile:
    from docie_bench.serving.placement_resolver import (
        PlacementNotFoundError,
        PlacementNotReadyError,
    )
    from docie_bench.serving.profile_resolver import resolve_extraction_profile

    try:
        return resolve_extraction_profile(model_profile=model)
    except PlacementNotReadyError as exc:
        raise HTTPException(status_code=409, detail=f"{model} is not loaded yet: {exc}") from exc
    except (PlacementNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=404, detail=f"model {model!r} not found: {exc}", headers=_DOMAIN_404
        ) from exc


def _decode(content_b64: str) -> bytes:
    try:
        data = base64.b64decode(content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="'content_b64' is not valid base64") from exc
    if not data:
        raise HTTPException(status_code=422, detail="'content_b64' is empty")
    return data


async def _read(payload: DocumentInput, *, data: bytes | None = None) -> DocumentText:
    if payload.content_b64 is None:
        return DocumentText([payload.text or ""], "text")
    raw = data if data is not None else _decode(payload.content_b64)
    suffix = Path(payload.filename or "").suffix.lower()
    doc = await asyncio.to_thread(read_document, raw, suffix)
    if doc.page_count > MAX_PAGES:
        raise HTTPException(
            status_code=413, detail=f"{doc.page_count} pages; the limit is {MAX_PAGES}"
        )
    return doc


def read_document(data: bytes, suffix: str) -> DocumentText:
    """Page texts of an uploaded file (a test seam: no OCR in unit tests)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            return extract_page_texts(path)
        except TooManyPagesError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - a corrupt upload is the caller's error
            raise HTTPException(
                status_code=422, detail=f"could not read the document: {exc}"
            ) from exc


def _predicted(scores: list[LabelScore], *, multi_label: bool) -> list[str]:
    if not scores or scores[0].score <= 0:
        return []
    if not multi_label:
        return [scores[0].label]
    return [item.label for item in scores if item.score >= MIN_CONFIDENCE]


def _page_results(
    doc: DocumentText, page_scores: list[list[LabelScore] | None]
) -> list[PageResult]:
    return [
        PageResult(
            page=n,
            labels=scores or [],
            top=scores[0].label if scores and scores[0].score > 0 else None,
            chars=len(text.strip()),
        )
        for n, (text, scores) in enumerate(zip(doc.pages, page_scores, strict=True), start=1)
    ]
