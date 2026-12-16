"""Per-API-key security policies under /v1/security/policies.

Access mirrors API key management: an operator (env key) is unscoped, a
company-signed-in user manages only their own tenant's policies, and a
Studio-issued key may manage none (a leaked key must not loosen its own
policy). With AUTH_REQUIRED=false every caller is treated as the operator.
Another tenant's policy reads as 404.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from docie_bench import authz
from docie_bench.platform.security import policy_store as store
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.platform.security.policy_enforcement import policy_tenant
from docie_bench.platform.security.policy_engine import (
    PII_OPERATORS,
    PII_TYPES,
    Decision,
    PolicySpec,
    StoredPolicy,
    checker_catalog,
    evaluate_with_guard,
)
from docie_bench.security import TenantContext, TenantDependency
from docie_bench.studio.models import utcnow

router = APIRouter(prefix="/v1/security", tags=["AI Security"])


class PolicyCreateRequest(PolicySpec):
    # Honoured only for an unscoped caller; a signed-in user always owns it.
    tenant_id: str | None = Field(default=None, max_length=128)


class SimulateRequest(BaseModel):
    text: str = Field(max_length=200_000)
    model: str | None = None
    surface: str | None = None


class DraftSimulateRequest(SimulateRequest):
    policy: PolicySpec


def _is_admin(tenant: TenantContext) -> bool:
    return tenant.operator or not tenant.authenticated


def _require_manage(tenant: TenantContext, permission: str = "policies:write") -> None:
    legacy = _is_admin(tenant) or tenant.studio_user
    if not authz.decide(tenant, permission, legacy=legacy):
        raise HTTPException(
            status_code=403,
            detail=(
                "Managing security policies requires a company sign-in or an operator key; "
                "a Studio-issued API key cannot change policies"
            ),
        )


def _scope(tenant: TenantContext) -> str | None:
    return None if _is_admin(tenant) else tenant.tenant_id


def _owner(tenant: TenantContext, requested: str | None, key_ids: list[str] | None = None) -> str:
    """Who owns a policy. Unscoped callers may name a tenant; with none named,
    the tenant of the keys it targets (when they agree), else their own."""
    if not _is_admin(tenant):
        return tenant.tenant_id
    if requested and requested.strip():
        return requested.strip()
    owners = store.key_tenants(key_ids or [])
    if len(owners) == 1:
        return owners.pop()
    return policy_tenant(tenant)


def _reject_foreign_keys(spec: PolicySpec, tenant_id: str) -> None:
    foreign = store.foreign_key_ids(spec.applies_to.key_ids, tenant_id)
    if foreign:
        raise HTTPException(
            status_code=422,
            detail=f"applies_to.key_ids not owned by tenant {tenant_id!r}: {', '.join(foreign)}",
        )


def _store_error(exc: store.PolicyStoreError) -> HTTPException:
    if isinstance(exc, store.PolicyConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=503, detail=str(exc))


async def _simulate(
    policy: StoredPolicy, body: SimulateRequest, audit: AuditDependency
) -> Decision:
    started = time.perf_counter()
    with audit.failing("policies.simulate", input_chars=len(body.text)):
        async with httpx.AsyncClient() as client:
            decision = await evaluate_with_guard(
                policy, body.text, model=body.model, surface=body.surface, http_client=client
            )
    audit(
        "policies.simulate",
        "masked" if decision.output_text is not None else decision.action,
        entity_counts=decision.pii_counts,
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=len(body.text),
    )
    return decision


@router.get("/policies")
def list_policies_route(tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant, "policies:read")
    scope = _scope(tenant)
    return {"policies": store.list_policies(tenant_id=scope), "scoped_to": scope}


@router.get("/policies/catalog")
def policy_catalog_route() -> dict[str, Any]:
    """What a policy may reference: guardrail checks, PII types, operators."""
    return {
        "checks": [
            {"name": c.name, "kind": c.kind, "description": c.description}
            for c in checker_catalog()
        ],
        "pii_types": list(PII_TYPES),
        "pii_operators": list(PII_OPERATORS),
    }


@router.get("/policies/effective")
def effective_policy_route(
    tenant: TenantDependency,
    key: str | None = Query(default=None, description="API key id (never the secret)."),
    surface: str | None = None,
    tenant_id: str | None = Query(default=None, description="Unscoped callers, with no key."),
) -> dict[str, Any]:
    """Which policy governs a key, and why. A client key may only ask about itself."""
    is_client_key = tenant.api_key_id is not None and not tenant.studio_user
    if is_client_key and not _is_admin(tenant):
        key = tenant.api_key_id
    else:
        _require_manage(tenant, "policies:read")
    label: str | None = None
    if key:
        info = store.key_info(key)
        scope = None if key == tenant.api_key_id else _scope(tenant)
        if info is None or (scope is not None and info[0] != scope):
            raise HTTPException(status_code=404, detail=f"no API key {key!r}")
        owner, label = info
    else:
        owner = _owner(tenant, tenant_id)
    resolved = store.resolve_policy(tenant_id=owner, key_id=key, surface=surface)
    return {
        "tenant_id": owner,
        "key": {"id": key, "label": label} if key else None,
        "policy": store.get_policy(resolved[0].id) if resolved else None,
        "matched_by": resolved[1] if resolved else None,
    }


@router.post("/policies/simulate")
async def simulate_draft_route(
    body: DraftSimulateRequest, tenant: TenantDependency, audit: AuditDependency
) -> Decision:
    """Evaluate an unsaved policy, for the editor's test panel."""
    _require_manage(tenant)
    draft = StoredPolicy(id="draft", spec=body.policy, updated_at=utcnow())
    return await _simulate(draft, body, audit)


@router.post("/policies", status_code=201)
def create_policy_route(body: PolicyCreateRequest, tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant)
    owner = _owner(tenant, body.tenant_id, body.applies_to.key_ids)
    spec = PolicySpec.model_validate(body.model_dump(exclude={"tenant_id"}))
    _reject_foreign_keys(spec, owner)
    try:
        return store.create_policy(spec, tenant_id=owner)
    except store.PolicyStoreError as exc:
        raise _store_error(exc) from exc


@router.get("/policies/{policy_id}")
def get_policy_route(policy_id: str, tenant: TenantDependency) -> dict[str, Any]:
    _require_manage(tenant, "policies:read")
    view = store.get_policy(policy_id, scope=_scope(tenant))
    if view is None:
        raise HTTPException(status_code=404, detail=f"no policy {policy_id!r}")
    return view


@router.put("/policies/{policy_id}")
def update_policy_route(
    policy_id: str, body: PolicySpec, tenant: TenantDependency
) -> dict[str, Any]:
    _require_manage(tenant)
    existing = store.get_policy(policy_id, scope=_scope(tenant))
    if existing is None:
        raise HTTPException(status_code=404, detail=f"no policy {policy_id!r}")
    _reject_foreign_keys(body, existing["tenant_id"])
    try:
        view = store.update_policy(policy_id, body, scope=_scope(tenant))
    except store.PolicyStoreError as exc:
        raise _store_error(exc) from exc
    if view is None:
        raise HTTPException(status_code=404, detail=f"no policy {policy_id!r}")
    return view


@router.delete("/policies/{policy_id}", status_code=204)
def delete_policy_route(policy_id: str, tenant: TenantDependency) -> Response:
    _require_manage(tenant)
    try:
        deleted = store.delete_policy(policy_id, scope=_scope(tenant))
    except store.PolicyStoreError as exc:
        raise _store_error(exc) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"no policy {policy_id!r}")
    return Response(status_code=204)


@router.post("/policies/{policy_id}/simulate")
async def simulate_policy_route(
    policy_id: str, body: SimulateRequest, tenant: TenantDependency, audit: AuditDependency
) -> Decision:
    """Run a saved policy against sample input; only its guard model is called."""
    _require_manage(tenant)
    policy = store.get_stored_policy(policy_id, scope=_scope(tenant))
    if policy is None:
        raise HTTPException(status_code=404, detail=f"no policy {policy_id!r}")
    return await _simulate(policy, body, audit)
