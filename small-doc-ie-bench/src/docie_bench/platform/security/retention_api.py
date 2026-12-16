"""Retention rules, purge and erasure requests under /v1/security/retention."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from docie_bench import authz
from docie_bench.platform.security import erasure, retention
from docie_bench.platform.security import retention_store as store
from docie_bench.security import TenantContext, TenantDependency
from docie_bench.storage.db import session_scope

router = APIRouter(prefix="/v1/security", tags=["AI Security"])


class RuleIn(BaseModel):
    data_class: str = Field(min_length=1, max_length=64)
    # None keeps the data forever.
    keep_days: int | None = Field(default=None, ge=1, le=36500)
    legal_hold: bool = False


class RulesUpdate(BaseModel):
    tenant_id: str | None = Field(default=None, max_length=128)
    rules: list[RuleIn] = Field(min_length=1, max_length=64)


class PurgeRequest(BaseModel):
    tenant_id: str | None = Field(default=None, max_length=128)
    data_classes: list[str] | None = Field(default=None, max_length=64)


class IdentifierIn(BaseModel):
    kind: Literal["email", "phone", "name", "customer_id"]
    value: str = Field(min_length=1, max_length=320)


class ErasureCreate(BaseModel):
    tenant_id: str | None = Field(default=None, max_length=128)
    identifiers: list[IdentifierIn] = Field(min_length=1, max_length=20)


def _require_operator(tenant: TenantContext, permission: str = "retention:write") -> None:
    """403 unless the caller holds an operator key (one in API_KEYS)."""
    if not authz.decide(tenant, permission, legacy=tenant.operator):
        raise HTTPException(
            status_code=403,
            detail=(
                "Changing retention or erasing data requires an operator key "
                "(one configured in API_KEYS)"
            ),
        )


def _target(tenant: TenantContext, requested: str | None) -> str:
    """The tenant acted on: an operator may name any tenant, others get their own."""
    if tenant.operator and requested and requested.strip():
        return requested.strip()
    return tenant.tenant_id


def _unavailable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


def _erasure_error(exc: erasure.ErasureError) -> HTTPException:
    if isinstance(exc, erasure.ErasureNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, erasure.ErasureConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


def _rules_view(tenant_id: str) -> dict[str, Any]:
    return {"tenant_id": tenant_id, "classes": retention.overview(tenant_id)}


@router.get("/retention/rules")
def get_retention_rules(
    tenant: TenantDependency, tenant_id: str | None = Query(default=None, max_length=128)
) -> dict[str, Any]:
    """Every data class with its item count, oldest item and retention rule."""
    try:
        return _rules_view(_target(tenant, tenant_id))
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.put("/retention/rules")
def put_retention_rules(body: RulesUpdate, tenant: TenantDependency) -> dict[str, Any]:
    _require_operator(tenant)
    target = _target(tenant, body.tenant_id)
    known = {c.name for c in retention.registry()}
    unknown = sorted({r.data_class for r in body.rules} - known)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown data class: {', '.join(unknown)}")
    try:
        with session_scope() as maybe:
            session = store.ready(maybe)
            for rule in body.rules:
                store.upsert_rule(
                    session,
                    tenant_id=target,
                    data_class=rule.data_class,
                    keep_days=rule.keep_days,
                    legal_hold=rule.legal_hold,
                    updated_by=tenant.tenant_id,
                )
        return _rules_view(target)
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post("/retention/preview")
def preview_retention_purge(body: PurgeRequest, tenant: TenantDependency) -> dict[str, Any]:
    """Dry run: what a purge would delete now, per data class. Deletes nothing."""
    try:
        return retention.run_purge(
            _target(tenant, body.tenant_id), dry_run=True, classes=body.data_classes
        )
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post("/retention/purge")
def run_retention_purge(body: PurgeRequest, tenant: TenantDependency) -> dict[str, Any]:
    """Purge now. Data classes under a legal hold are never touched."""
    _require_operator(tenant, "retention:execute")
    try:
        return retention.run_purge(
            _target(tenant, body.tenant_id),
            dry_run=False,
            classes=body.data_classes,
            actor=tenant.tenant_id,
        )
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/erasure")
def list_erasure_requests(
    tenant: TenantDependency,
    tenant_id: str | None = Query(default=None, max_length=128),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    target = _target(tenant, tenant_id)
    try:
        return {"tenant_id": target, "requests": erasure.list_requests(tenant=target, limit=limit)}
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post("/erasure", status_code=201)
def create_erasure_request(body: ErasureCreate, tenant: TenantDependency) -> dict[str, Any]:
    """Search every data class for the subject. Nothing is erased yet: review
    the findings, then call ``/execute``."""
    _require_operator(tenant)
    try:
        return erasure.create_request(
            tenant=_target(tenant, body.tenant_id),
            identifiers=[(i.kind, i.value) for i in body.identifiers],
            actor=tenant.tenant_id,
        )
    except erasure.ErasureError as exc:
        raise _erasure_error(exc) from exc
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/erasure/{request_id}")
def get_erasure_request(
    request_id: str,
    tenant: TenantDependency,
    tenant_id: str | None = Query(default=None, max_length=128),
) -> dict[str, Any]:
    try:
        return erasure.get_request(request_id, tenant=_target(tenant, tenant_id))
    except erasure.ErasureError as exc:
        raise _erasure_error(exc) from exc
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post("/erasure/{request_id}/execute")
def execute_erasure_request(
    request_id: str,
    tenant: TenantDependency,
    tenant_id: str | None = Query(default=None, max_length=128),
) -> dict[str, Any]:
    """Erase every reviewed finding and issue the certificate."""
    _require_operator(tenant, "retention:execute")
    try:
        return erasure.execute_request(
            request_id, tenant=_target(tenant, tenant_id), actor=tenant.tenant_id
        )
    except erasure.ErasureError as exc:
        raise _erasure_error(exc) from exc
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.get("/erasure/{request_id}/certificate")
def get_erasure_certificate(
    request_id: str,
    tenant: TenantDependency,
    tenant_id: str | None = Query(default=None, max_length=128),
) -> Response:
    try:
        cert = erasure.certificate(request_id, tenant=_target(tenant, tenant_id))
    except erasure.ErasureError as exc:
        raise _erasure_error(exc) from exc
    except store.RetentionStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
    return Response(
        content=json.dumps(cert, indent=2, sort_keys=True),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="erasure-certificate-{request_id}.json"'
        },
    )
