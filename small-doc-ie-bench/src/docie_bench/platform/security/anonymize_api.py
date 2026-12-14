"""POST /v1/security/anonymize and /deanonymize: reversible masking."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
