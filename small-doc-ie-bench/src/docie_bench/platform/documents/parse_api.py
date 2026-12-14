"""POST /v1/documents/parse: documents to text, markdown and layout."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
