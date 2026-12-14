"""Workflow triggers (webhooks, watched buckets/folders) under /v1/workflows/triggers."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
