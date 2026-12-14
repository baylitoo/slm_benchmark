"""POST /v1/documents/embed: chunks, page images or PDFs to vectors."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
