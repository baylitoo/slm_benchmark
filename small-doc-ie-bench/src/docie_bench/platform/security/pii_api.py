"""POST /v1/security/pii/detect: personal data spans in text."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
