"""POST /v1/security/verify: answer grounding against sources."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
