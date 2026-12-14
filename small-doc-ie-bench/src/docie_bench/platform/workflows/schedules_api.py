"""Cron schedules that trigger workflows, under /v1/workflows/schedules."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
