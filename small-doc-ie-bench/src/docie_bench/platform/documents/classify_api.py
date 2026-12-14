"""POST /v1/documents/classify and /split: document types and bundle splitting."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
