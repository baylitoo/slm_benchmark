"""Mounts every product route module under one router (included by api.py)."""

from __future__ import annotations

from fastapi import APIRouter

from docie_bench.platform.documents import (
    batch_api,
    chunk_api,
    classify_api,
    einvoice_api,
    embed_api,
    parse_api,
    search_api,
    tables_api,
    transform_api,
)
from docie_bench.platform.inference import savings_api
from docie_bench.platform.products import PRODUCTS, ProductView
from docie_bench.platform.security import (
    anonymize_api,
    audit_api,
    gateway_api,
    guardrails_api,
    pii_api,
    policies_api,
    redact_api,
    retention_api,
    verify_api,
)
from docie_bench.platform.workflows import (
    assistant_api,
    connectors_api,
    definitions_api,
    runs_api,
    schedules_api,
    templates_api,
    triggers_api,
)

platform_router = APIRouter()


@platform_router.get("/v1/platform/products", response_model=list[ProductView], tags=["Platform"])
def list_products() -> list[ProductView]:
    return PRODUCTS


# Order matters: modules with static paths under /v1/workflows (runs,
# schedules, triggers, templates, connectors, steps) mount before the
# definitions module, whose /v1/workflows/{name} would otherwise capture them.
for _module in (
    parse_api,
    chunk_api,
    embed_api,
    search_api,
    classify_api,
    tables_api,
    transform_api,
    batch_api,
    einvoice_api,
    pii_api,
    anonymize_api,
    guardrails_api,
    audit_api,
    redact_api,
    gateway_api,
    policies_api,
    verify_api,
    retention_api,
    runs_api,
    schedules_api,
    triggers_api,
    templates_api,
    connectors_api,
    assistant_api,
    definitions_api,
    savings_api,
):
    platform_router.include_router(_module.router)
