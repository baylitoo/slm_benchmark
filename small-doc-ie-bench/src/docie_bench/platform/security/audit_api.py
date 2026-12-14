"""GET /v1/security/audit: the security decision log."""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from docie_bench.platform.security import audit_store
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/security", tags=["AI Security"])


class AuditEventView(BaseModel):
    id: int
    created_at: str | None
    api_key_id: str | None
    action: str
    verdict: str
    entity_counts: dict[str, int]
    latency_ms: int | None
    input_chars: int | None
    overhead_ms: int | None = None
    request_id: str | None
    node_id: str | None


class AuditPage(BaseModel):
    events: list[AuditEventView]
    next_cursor: int | None
    total: int


class AuditSummary(BaseModel):
    window: str
    events: int
    blocked: int
    entities_detected: int
    entities_masked: int
    by_action: dict[str, int]
    by_verdict: dict[str, int]
    by_entity_type: dict[str, int]


@router.get("/audit", response_model=AuditPage)
def list_audit_events(
    tenant: TenantDependency,
    action: str | None = None,
    verdict: str | None = None,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
    key: str | None = Query(default=None, description="Studio-issued API key id"),
    cursor: int | None = Query(default=None, description="next_cursor of the previous page"),
    limit: int = Query(default=50, ge=1, le=500),
) -> AuditPage:
    """This tenant's security events, newest first. Never contains inspected text."""
    filters = audit_store.AuditFilters(
        action=action, verdict=verdict, since=since, until=until, api_key_id=key
    )
    page = audit_store.query_events(
        tenant_id=tenant.tenant_id, filters=filters, limit=limit, cursor=cursor
    )
    return AuditPage.model_validate(page)


@router.get("/audit/summary", response_model=AuditSummary)
def audit_summary(tenant: TenantDependency, window: str = "24h") -> AuditSummary:
    """Counts per action, verdict and entity type over ``window`` (1h, 24h, 7d, 30d)."""
    hours = audit_store.WINDOW_HOURS.get(window)
    if hours is None:
        allowed = ", ".join(audit_store.WINDOW_HOURS)
        detail = f"window must be one of {allowed} (got {window!r})"
        raise HTTPException(status_code=400, detail=detail)
    counts = audit_store.summary(tenant_id=tenant.tenant_id, window_hours=hours)
    return AuditSummary(window=window, **counts)
