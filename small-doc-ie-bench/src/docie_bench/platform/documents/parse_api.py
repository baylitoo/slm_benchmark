"""POST /v1/documents/parse: documents to text, markdown and layout."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from docie_bench.platform.documents.parsing import (
    ALL_FORMATS,
    OutputFormat,
    ParseBlock,
    ParseError,
    ParsePage,
    ParseResponse,
    ParseStrategy,
    list_strategies,
    parse_document,
    parse_page_range,
)
from docie_bench.security import TenantDependency, read_validated_upload
from docie_bench.settings import get_settings

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])


@router.get("/parse/strategies", response_model=list[ParseStrategy])
def get_parse_strategies() -> list[ParseStrategy]:
    """Every parsing strategy, whether it can run here, and what it returns."""
    return list_strategies()


@router.post("/parse", response_model=ParseResponse)
async def parse(
    tenant: TenantDependency,
    file: Annotated[UploadFile, File()],
    strategy: Annotated[str | None, Form()] = None,
    pages: Annotated[str | None, Form(description="Page range, e.g. 1-3,5")] = None,
    language: Annotated[str | None, Form()] = None,
    formats: Annotated[
        str | None, Form(description="Comma-separated subset of text,markdown,blocks")
    ] = None,
    model: Annotated[
        str | None, Form(description="Audio only: the speech-to-text deployment")
    ] = None,
) -> Any:
    """Parse one PDF or image into pages, blocks, text and markdown. An audio
    file is transcribed instead: one page per segment, with its time range."""
    if is_audio_upload(file):
        return await _parse_audio(tenant, file, model=model, language=language)
    settings = get_settings()
    try:
        page_set = parse_page_range(pages)
        wanted = _formats(formats)
    except ParseError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    body, suffix, _mime = await read_validated_upload(
        file,
        max_bytes=settings.max_upload_bytes,
        allowed_mime_types=settings.allowed_mime_types,
    )
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(body)
        tmp_path = Path(tmp.name)
    try:
        return await run_in_threadpool(
            parse_document,
            tmp_path,
            strategy=strategy or settings.default_ocr_backend,
            pages=page_set,
            language=language or None,
            formats=wanted,
        )
    except ParseError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def is_audio_upload(file: UploadFile) -> bool:
    """Audio by its name or declared type; checked before the document
    allow-list, which audio is deliberately not on."""
    from docie_bench.audio import AUDIO_MIME_BY_SUFFIX

    name = (file.filename or "").lower()
    if any(name.endswith(suffix) for suffix in AUDIO_MIME_BY_SUFFIX):
        return True
    return (file.content_type or "").lower().startswith("audio/")


def speech_deployments() -> list[str]:
    """Deployments of a transcription-family model across the fleet: this
    node's file, plus the routable placements other nodes publish."""
    from docie_bench.serving.model_store import FAMILIES
    from docie_bench.serving.profile_resolver import (
        _catalog_family,
        _default_live_deployments,
        _profiles_on_other_nodes,
        _store_family,
    )

    candidates: list[tuple[str, str | None]] = [
        (record.spec.name, getattr(record.spec.launch, "alias", None))
        for record in _default_live_deployments()
    ]
    known = {name for name, _ in candidates}
    candidates += [
        (name, profile.model) for name, profile in _profiles_on_other_nodes(known, {}).items()
    ]
    names = []
    for name, alias in candidates:
        family = None
        for key in (name, alias):
            if key and (family := _store_family(key) or _catalog_family(key)):
                break
        contract = FAMILIES.get(family or "")
        if contract is not None and contract.transcription:
            names.append(name)
    return sorted(names)


async def _parse_audio(
    tenant: Any, file: UploadFile, *, model: str | None, language: str | None
) -> Any:
    from docie_bench import authz
    from docie_bench.audio import AudioUploadError, prepare_audio, read_audio_upload
    from docie_bench.chat_api import transcribe_chunks
    from docie_bench.ocr.artifact import OCRQualitySignals

    if not authz.decide(tenant, "documents:execute", legacy=True):
        raise HTTPException(status_code=403, detail="requires the documents:execute permission")
    if not model:
        found = speech_deployments()
        if not found:
            raise HTTPException(
                status_code=409,
                detail=(
                    "this is an audio file and no speech-to-text model is deployed; add "
                    "ggml-org/cohere-transcribe-2.0-nano-GGUF from Models and deploy it"
                ),
            )
        if len(found) > 1:
            raise HTTPException(
                status_code=422,
                detail=f"several speech-to-text models are deployed; choose one: {found}",
            )
        model = found[0]
    if language is not None and not (2 <= len(language) <= 16):
        raise HTTPException(status_code=422, detail="language must be an ISO-639-1 code")
    started = time.perf_counter()
    try:
        upload = await read_audio_upload(file, max_bytes=get_settings().max_upload_bytes)
        chunks = await prepare_audio(upload)
    except AudioUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    outcome = await transcribe_chunks(tenant, model, chunks, language=language)
    if isinstance(outcome, JSONResponse):
        return outcome  # a 202 while the model loads, or the upstream error
    pages = []
    for number, part in enumerate(outcome.parts, start=1):
        text = str(part.get("text") or "").strip()
        start, end = part.get("start_s"), part.get("end_s")
        pages.append(
            ParsePage(
                page=number,
                text=text,
                markdown=f"**{_clock(start)}–{_clock(end)}** {text}".strip(),
                blocks=[ParseBlock(id=f"p{number}-b1", text=text, kind="line")] if text else [],
                start_s=start,
                end_s=end,
            )
        )
    text = "\n\n".join(p.text or "" for p in pages if p.text)
    return ParseResponse(
        strategy="transcribe",
        backend_version=outcome.deployment,
        page_count=len(pages),
        pages=pages,
        text=text,
        markdown="\n\n".join(p.markdown or "" for p in pages if p.text),
        latency_ms=int((time.perf_counter() - started) * 1000),
        cache_hit=False,
        quality=OCRQualitySignals(
            character_count=len(text),
            block_count=sum(len(p.blocks) for p in pages),
            page_count=len(pages),
            empty=not text,
            low_quality=not text,
            reasons=[] if text else ["no speech detected"],
        ),
    )


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    whole = int(seconds)
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _formats(raw: str | None) -> tuple[OutputFormat, ...]:
    if raw is None or not raw.strip():
        return ALL_FORMATS
    requested = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = [part for part in requested if part not in ALL_FORMATS]
    if unknown:
        raise ParseError(422, f"Unknown output format(s): {', '.join(unknown)}")
    return tuple(cast(OutputFormat, part) for part in requested)
