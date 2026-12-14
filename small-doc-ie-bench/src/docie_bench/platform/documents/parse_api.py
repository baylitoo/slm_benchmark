"""POST /v1/documents/parse: documents to text, markdown and layout."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from docie_bench.platform.documents.parsing import (
    ALL_FORMATS,
    OutputFormat,
    ParseError,
    ParseResponse,
    ParseStrategy,
    list_strategies,
    parse_document,
    parse_page_range,
)
from docie_bench.security import read_validated_upload
from docie_bench.settings import get_settings

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])


@router.get("/parse/strategies", response_model=list[ParseStrategy])
def get_parse_strategies() -> list[ParseStrategy]:
    """Every parsing strategy, whether it can run here, and what it returns."""
    return list_strategies()


@router.post("/parse", response_model=ParseResponse)
async def parse(
    file: Annotated[UploadFile, File()],
    strategy: Annotated[str | None, Form()] = None,
    pages: Annotated[str | None, Form(description="Page range, e.g. 1-3,5")] = None,
    language: Annotated[str | None, Form()] = None,
    formats: Annotated[
        str | None, Form(description="Comma-separated subset of text,markdown,blocks")
    ] = None,
) -> ParseResponse:
    """Parse one PDF or image into pages, blocks, text and markdown."""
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


def _formats(raw: str | None) -> tuple[OutputFormat, ...]:
    if raw is None or not raw.strip():
        return ALL_FORMATS
    requested = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = [part for part in requested if part not in ALL_FORMATS]
    if unknown:
        raise ParseError(422, f"Unknown output format(s): {', '.join(unknown)}")
    return tuple(cast(OutputFormat, part) for part in requested)
