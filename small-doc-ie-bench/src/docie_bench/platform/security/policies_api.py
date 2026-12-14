"""Per-API-key security policies under /v1/security/policies."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
