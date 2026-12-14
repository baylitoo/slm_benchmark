"""Retention rules, purge and erasure requests under /v1/security/retention."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/security", tags=["AI Security"])
