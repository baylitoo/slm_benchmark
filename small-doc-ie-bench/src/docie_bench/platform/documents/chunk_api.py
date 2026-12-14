"""POST /v1/documents/chunk: parsed text to retrieval-ready chunks."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
