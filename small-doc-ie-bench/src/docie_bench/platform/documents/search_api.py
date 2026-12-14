"""Collections, indexing, search and cited Q&A under /v1/documents/collections."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
