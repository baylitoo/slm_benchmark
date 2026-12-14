"""POST /v1/documents/summarize, /translate, /compare."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
