"""GET /v1/security/audit: the security decision log."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
