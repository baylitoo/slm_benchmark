"""Workflow execution and run history under /v1/workflows/runs."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

import inngest
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from docie_bench.permissions import require
from docie_bench.platform.workflows import run_store, runs_service
from docie_bench.platform.workflows.contracts import (
    RUN_REQUESTED_EVENT,
    RunRecord,
    RunRequest,
    RunStatus,
)
from docie_bench.security import TenantContext, TenantDependency

logger = logging.getLogger("docie_bench.platform.workflows")

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])


class StartRunRequest(BaseModel):
    input: dict[str, Any] = Field(default_factory=dict)
    # A WorkflowSpec to run without saving it; wins over the saved definition.
    spec: dict[str, Any] | None = None
    trigger: Literal["manual", "api"] = "api"
    # Steps that write outside the platform are simulated, not sent.
    dry_run: bool = False


class StartRunResponse(BaseModel):
    run_id: str
    status: RunStatus
    # "inngest": queued as a durable job; "inline": running in the API process.
    mode: Literal["inngest", "inline"]


def _scope(tenant: TenantContext) -> str | None:
    return None if tenant.operator or not tenant.authenticated else tenant.tenant_id


def _inngest_configured() -> bool:
    forced = os.getenv("DOCIE_WORKFLOW_EXECUTION", "").strip().lower()
    if forced in {"inline", "inngest"}:
        return forced == "inngest"
    dev = os.getenv("INNGEST_DEV", "").strip().lower() not in {"", "0", "false", "no"}
    return dev or bool(os.getenv("INNGEST_EVENT_KEY") or os.getenv("INNGEST_BASE_URL"))


def _unavailable(exc: run_store.RunStoreUnavailableError) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


@router.post(
    "/{name}/runs",
    status_code=202,
    response_model=StartRunResponse,
    dependencies=[require("runs:execute")],
)
async def start_run(
    name: str,
    payload: StartRunRequest,
    tenant: TenantDependency,
    background: BackgroundTasks,
) -> StartRunResponse:
    try:
        spec = await runs_service.resolve_spec(name, payload.spec)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"invalid inline spec: {exc}") from exc
    if spec is None:
        raise HTTPException(
            status_code=404,
            detail=f"workflow '{name}' is not defined (save it first or pass an inline spec)",
            headers={"X-Docie-Error": "not_found"},
        )
    try:
        record = run_store.create_run(
            workflow=name,
            inputs=payload.input,
            trigger=payload.trigger,
            tenant_id=tenant.tenant_id,
            dry_run=payload.dry_run,
        )
    except run_store.RunStoreUnavailableError as exc:
        raise _unavailable(exc) from exc

    if _inngest_configured():
        from docie_bench.inngest.client import inngest_client

        request = RunRequest(
            workflow=name,
            input=payload.input,
            trigger=payload.trigger,
            dry_run=payload.dry_run,
        )
        data = {
            **request.model_dump(mode="json"),
            "run_id": record.id,
            "tenant_id": tenant.tenant_id,
            "spec": payload.spec,
        }
        try:
            await inngest_client.send(inngest.Event(name=RUN_REQUESTED_EVENT, data=data))
            return StartRunResponse(run_id=record.id, status=record.status, mode="inngest")
        except Exception as exc:  # noqa: BLE001 - queue down: run here instead
            logger.warning(
                "workflow run %s: queue unreachable (%s); running inline", record.id, exc
            )

    background.add_task(runs_service.drive_run, record.id, spec)
    return StartRunResponse(run_id=record.id, status=record.status, mode="inline")


@router.get("/runs", response_model=list[RunRecord])
def list_runs(
    tenant: TenantDependency,
    workflow: str | None = None,
    status: RunStatus | None = None,
    limit: int = Query(100, ge=1, le=500),
    include_dry_runs: bool = False,
) -> list[RunRecord]:
    """Newest first; dry runs are left out unless ``include_dry_runs`` is true."""
    try:
        return run_store.list_runs(
            tenant_id=_scope(tenant),
            workflow=workflow,
            status=status,
            limit=limit,
            include_dry_runs=include_dry_runs,
        )
    except run_store.RunStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


def _get_or_404(run: RunRecord | None, run_id: str) -> RunRecord:
    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"run '{run_id}' not found",
            headers={"X-Docie-Error": "not_found"},
        )
    return run


@router.get("/runs/{run_id}", response_model=RunRecord)
def get_run(run_id: str, tenant: TenantDependency) -> RunRecord:
    try:
        return _get_or_404(run_store.get_run(run_id, tenant_id=_scope(tenant)), run_id)
    except run_store.RunStoreUnavailableError as exc:
        raise _unavailable(exc) from exc


@router.post(
    "/runs/{run_id}/cancel",
    response_model=RunRecord,
    dependencies=[require("runs:write")],
)
def cancel_run(run_id: str, tenant: TenantDependency) -> RunRecord:
    """Stop a queued or running run before its next step; a finished run is unchanged."""
    try:
        return _get_or_404(run_store.cancel_run(run_id, tenant_id=_scope(tenant)), run_id)
    except run_store.RunStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
