"""Privacy gateway: OpenAI-compatible proxy masking PII before a frontier provider."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
