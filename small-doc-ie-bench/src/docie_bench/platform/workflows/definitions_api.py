"""CRUD for workflow definitions under /v1/workflows."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
