"""Workflow template gallery under /v1/workflows/templates."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
