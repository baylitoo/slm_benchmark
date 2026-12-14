"""Output connectors (webhook, S3, email) under /v1/workflows/connectors."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
