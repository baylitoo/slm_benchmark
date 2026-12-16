"""Output connectors (webhook, S3, email) under /v1/workflows/connectors."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field, ValidationError

from docie_bench.permissions import require
from docie_bench.platform.workflows import connector_store as store
from docie_bench.platform.workflows.delivery import (
    SAMPLE_PAYLOAD,
    SECRET_FIELDS,
    TEMPLATE_VARS,
    DeliveryContext,
    DeliveryResult,
)
from docie_bench.security import TenantDependency
from docie_bench.studio.key_crypto import KeyEncryptionUnavailableError, encryption_configured

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])

_NOT_FOUND = {"X-Docie-Error": "not_found"}
ConnectorKind = Literal["webhook", "s3", "email"]


class ConnectorIn(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    kind: ConnectorKind
    description: str = Field(default="", max_length=500)
    config: dict[str, Any] = Field(default_factory=dict)
    # Write-only; never returned. GET /connectors lists the field names per kind.
    secrets: dict[str, str | None] = Field(default_factory=dict)


class ConnectorUpdate(BaseModel):
    description: str | None = Field(default=None, max_length=500)
    config: dict[str, Any] = Field(default_factory=dict)
    # A blank or missing secret keeps the stored value.
    secrets: dict[str, str | None] = Field(default_factory=dict)
    clear_secrets: list[str] = Field(default_factory=list)


class ConnectorView(BaseModel):
    name: str
    kind: ConnectorKind
    description: str = ""
    config: dict[str, Any]
    secrets_set: list[str]
    last_status: str | None = None
    last_delivery_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ConnectorList(BaseModel):
    connectors: list[ConnectorView]
    encryption_configured: bool
    secret_fields: dict[str, list[str]]
    template_variables: list[str]


class DeliverRequest(BaseModel):
    payload: Any = None
    workflow: str = Field(default="api", max_length=128)
    run_id: str | None = Field(default=None, max_length=64)
    step_id: str | None = Field(default=None, max_length=64)
    filename: str | None = Field(default=None, max_length=200)


class DeliveryView(BaseModel):
    id: str
    connector: str
    kind: str
    status: str
    test: bool
    workflow: str | None = None
    run_id: str | None = None
    step_id: str | None = None
    target: str
    attempts: int
    response_status: int | None = None
    bytes: int
    sha256: str | None = None
    duration_ms: int
    error: str | None = None
    created_at: str | None = None


class DeliveryOutcome(DeliveryResult):
    delivery_id: str


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except store.ConnectorNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc), headers=_NOT_FOUND) from exc
    except store.ConnectorConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (store.ConnectorStoreUnavailableError, KeyEncryptionUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValidationError as exc:
        issues = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'config'}: {e['msg']}" for e in exc.errors()
        )
        raise HTTPException(status_code=422, detail=issues) from exc
    except (store.ConnectorStoreError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/connectors", response_model=ConnectorList)
def list_connectors(tenant: TenantDependency) -> ConnectorList:
    with _errors():
        rows = store.list_connectors(tenant.tenant_id)
    return ConnectorList(
        connectors=[ConnectorView.model_validate(r) for r in rows],
        encryption_configured=encryption_configured(),
        secret_fields={k: list(v) for k, v in SECRET_FIELDS.items()},
        template_variables=sorted(TEMPLATE_VARS),
    )


@router.post(
    "/connectors",
    response_model=ConnectorView,
    status_code=201,
    dependencies=[require("connectors:write")],
)
def create_connector(payload: ConnectorIn, tenant: TenantDependency) -> dict[str, Any]:
    with _errors():
        return store.create_connector(
            tenant_id=tenant.tenant_id,
            name=payload.name,
            kind=payload.kind,
            config=payload.config,
            secrets=payload.secrets,
            description=payload.description,
        )


@router.get("/connectors/deliveries", response_model=list[DeliveryView])
def list_deliveries(
    tenant: TenantDependency,
    connector: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    with _errors():
        return store.list_deliveries(tenant_id=tenant.tenant_id, connector=connector, limit=limit)


@router.get("/connectors/{name}", response_model=ConnectorView)
def get_connector(name: str, tenant: TenantDependency) -> dict[str, Any]:
    with _errors():
        return store.get_connector(name, tenant_id=tenant.tenant_id)


@router.put(
    "/connectors/{name}",
    response_model=ConnectorView,
    dependencies=[require("connectors:write")],
)
def update_connector(
    name: str, payload: ConnectorUpdate, tenant: TenantDependency
) -> dict[str, Any]:
    with _errors():
        return store.update_connector(
            name,
            tenant_id=tenant.tenant_id,
            config=payload.config,
            secrets=payload.secrets,
            clear_secrets=payload.clear_secrets,
            description=payload.description,
        )


@router.delete("/connectors/{name}", status_code=204, dependencies=[require("connectors:write")])
def delete_connector(name: str, tenant: TenantDependency) -> Response:
    with _errors():
        store.delete_connector(name, tenant_id=tenant.tenant_id)
    return Response(status_code=204)


async def _deliver(
    name: str, payload: Any, ctx: DeliveryContext, tenant_id: str
) -> DeliveryOutcome:
    with _errors():
        outcome = await store.deliver_and_log(name, payload, ctx, tenant_id=tenant_id)
    return DeliveryOutcome.model_validate(outcome)


@router.post(
    "/connectors/{name}/test",
    response_model=DeliveryOutcome,
    dependencies=[require("connectors:execute")],
)
async def test_connector(name: str, tenant: TenantDependency) -> DeliveryOutcome:
    """Send a small sample payload through the connector and log it as a test."""
    ctx = DeliveryContext(workflow="connector-test", step_id="test", test=True)
    return await _deliver(name, SAMPLE_PAYLOAD, ctx, tenant.tenant_id)


@router.post(
    "/connectors/{name}/deliver",
    response_model=DeliveryOutcome,
    dependencies=[require("connectors:execute")],
)
async def deliver_payload(
    name: str, payload: DeliverRequest, tenant: TenantDependency
) -> DeliveryOutcome:
    """Deliver a payload now through the caller's own connector."""
    ctx = DeliveryContext(
        workflow=payload.workflow,
        run_id=payload.run_id,
        step_id=payload.step_id,
        filename=payload.filename,
    )
    return await _deliver(name, payload.payload, ctx, tenant.tenant_id)
