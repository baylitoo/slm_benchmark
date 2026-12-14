"""POST /v1/security/guardrails/check: prompt injection and unsafe content."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
