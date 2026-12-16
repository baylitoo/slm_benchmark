"""CRUD for workflow definitions under /v1/workflows."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from starlette.convertors import Convertor, register_url_convertor

from docie_bench.permissions import require
from docie_bench.platform.workflows import definition_store as store
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.step_catalog import STEP_CATALOG, StepKindInfo
from docie_bench.platform.workflows.validation import (
    RESERVED_NAMES,
    ValidationReport,
    egress_issues,
    in_run_order,
    validate_workflow,
)

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])

_Payload = Annotated[dict[str, Any], Body()]
_DOMAIN_404 = {"X-Docie-Error": "not_found"}


class _WorkflowName(Convertor[str]):
    """A workflow name that never shadows the sibling /runs and /schedules routes."""

    regex = r"(?!(?:" + "|".join(sorted(RESERVED_NAMES)) + r")$)[a-z][a-z0-9-]{0,62}"

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor("workflow_name", _WorkflowName())


def _parse(payload: dict[str, Any]) -> tuple[WorkflowSpec, bool]:
    spec, report = validate_workflow(payload)
    errors = report.errors if spec is None or not report.valid else egress_issues(spec)
    if spec is None or errors:
        detail = [{"loc": [issue.path], "msg": issue.message} for issue in errors]
        raise HTTPException(status_code=422, detail=detail)
    # Saved in run order, so a reader that walks the list never meets a step
    # before one it needs.
    return in_run_order(spec), bool(payload.get("enabled", True))


def _store_error(exc: store.WorkflowStoreError) -> HTTPException:
    if isinstance(exc, store.WorkflowUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, store.WorkflowConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, store.WorkflowNotFoundError):
        return HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404)
    return HTTPException(status_code=422, detail=str(exc))


@router.get("/steps", response_model=list[StepKindInfo])
def list_step_kinds() -> list[StepKindInfo]:
    return STEP_CATALOG


@router.post("/validate", response_model=ValidationReport)
def validate_route(payload: _Payload) -> ValidationReport:
    spec, report = validate_workflow(payload)
    if spec is None or not report.valid:
        return report
    errors = egress_issues(spec)
    return ValidationReport(valid=not errors, errors=errors)


@router.get("")
def list_workflows_route() -> list[dict[str, Any]]:
    return store.list_workflows()


@router.post("", status_code=201, dependencies=[require("workflows:write")])
def create_workflow_route(payload: _Payload) -> dict[str, Any]:
    spec, enabled = _parse(payload)
    try:
        return store.create_workflow(spec, enabled=enabled)
    except store.WorkflowStoreError as exc:
        raise _store_error(exc) from exc


@router.get("/{name:workflow_name}")
def get_workflow_route(name: str) -> dict[str, Any]:
    view = store.get_workflow(name)
    if view is None:
        raise HTTPException(
            status_code=404, detail=f"workflow {name!r} does not exist", headers=_DOMAIN_404
        )
    return view


@router.put("/{name:workflow_name}", dependencies=[require("workflows:write")])
def update_workflow_route(name: str, payload: _Payload) -> dict[str, Any]:
    spec, enabled = _parse(payload)
    try:
        return store.update_workflow(name, spec, enabled=enabled)
    except store.WorkflowStoreError as exc:
        raise _store_error(exc) from exc


@router.delete("/{name:workflow_name}", dependencies=[require("workflows:write")])
def delete_workflow_route(name: str) -> dict[str, str]:
    try:
        store.delete_workflow(name)
    except store.WorkflowStoreError as exc:
        raise _store_error(exc) from exc
    return {"deleted": name}
