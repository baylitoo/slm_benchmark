"""POST /v1/documents/tables: tables to CSV/JSON."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from docie_bench.platform.documents.tables import (
    ExtractedTable,
    Strategy,
    StrategyInfo,
    TableError,
    available_strategies,
    extract_tables,
    parse_pages,
    render,
)
from docie_bench.security import read_validated_upload
from docie_bench.settings import get_settings

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])


class TablesResponse(BaseModel):
    strategy: Strategy
    filename: str
    tables: list[ExtractedTable]


@router.get("/tables/strategies", response_model=list[StrategyInfo])
def table_strategies() -> list[StrategyInfo]:
    return available_strategies()


@router.post("/tables", response_model=None)
async def extract_document_tables(
    file: Annotated[UploadFile, File()],
    strategy: Annotated[Strategy, Form()] = "geometry",
    pages: Annotated[str | None, Form()] = None,
    format: Annotated[Literal["json", "csv", "markdown"], Form()] = "json",  # noqa: A002
    ocr_backend: Annotated[str | None, Form()] = None,
    model: Annotated[str | None, Form()] = None,
    merge_pages: Annotated[bool, Form()] = True,
    normalize_numbers: Annotated[bool, Form()] = False,
) -> TablesResponse | PlainTextResponse:
    """Detect the tables in a PDF or image and return them as JSON, CSV or markdown."""
    settings = get_settings()
    body, suffix, _mime = await read_validated_upload(
        file,
        max_bytes=settings.max_upload_bytes,
        allowed_mime_types=settings.allowed_mime_types,
    )
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(body)
        path = Path(tmp.name)
    try:
        tables = await run_in_threadpool(
            extract_tables,
            path,
            strategy=strategy,
            pages=parse_pages(pages),
            ocr_backend=ocr_backend,
            model=model,
            merge_pages=merge_pages,
            numbers=normalize_numbers,
        )
    except TableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Vision model call failed: {exc}") from exc
    except RuntimeError as exc:
        # A served model that is not deployed, or a missing optional OCR engine.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)
    if format == "csv":
        return PlainTextResponse(render(tables, "csv"), media_type="text/csv")
    if format == "markdown":
        return PlainTextResponse(render(tables, "markdown"), media_type="text/markdown")
    return TablesResponse(strategy=strategy, filename=file.filename or "upload", tables=tables)
