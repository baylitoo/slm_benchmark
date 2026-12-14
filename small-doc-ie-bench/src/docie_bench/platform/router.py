"""Mounts every product route module under one router (included by api.py)."""

from __future__ import annotations

from fastapi import APIRouter

from docie_bench.platform.documents import chunk_api, embed_api, parse_api
from docie_bench.platform.products import PRODUCTS, ProductView
from docie_bench.platform.security import anonymize_api, audit_api, guardrails_api, pii_api
from docie_bench.platform.workflows import definitions_api, runs_api, schedules_api

platform_router = APIRouter()


@platform_router.get("/v1/platform/products", response_model=list[ProductView], tags=["Platform"])
def list_products() -> list[ProductView]:
    return PRODUCTS


for _module in (
    parse_api,
    chunk_api,
    embed_api,
    pii_api,
    anonymize_api,
    guardrails_api,
    audit_api,
    definitions_api,
    runs_api,
    schedules_api,
):
    platform_router.include_router(_module.router)
