"""POST /v1/security/redact/pdf: visual PII redaction on PDFs."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
