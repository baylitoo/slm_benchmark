"""GET /v1/inference/savings: self-hosted usage priced at frontier API rates."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/inference", tags=["Inference"])
