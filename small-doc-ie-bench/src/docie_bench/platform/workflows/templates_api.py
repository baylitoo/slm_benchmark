"""Workflow template gallery under /v1/workflows/templates."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from docie_bench.permissions import require
from docie_bench.platform.workflows.templates import (
    TEMPLATES,
    InstallError,
    InstallResult,
    TemplateSummary,
    WorkflowTemplate,
    get_template,
    install_template,
)

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])


class InstallRequest(BaseModel):
    name: str | None = Field(
        default=None,
        pattern=r"^[a-z][a-z0-9-]{0,62}$",
        description="Workflow name to install under; defaults to the template id.",
    )


def _template(template_id: str) -> WorkflowTemplate:
    template = get_template(template_id)
    if template is None:
        raise HTTPException(status_code=404, detail=f"Unknown template {template_id!r}")
    return template


@router.get("/templates", response_model=list[TemplateSummary])
def list_templates(industry: str | None = Query(default=None)) -> list[TemplateSummary]:
    """Every ready-made workflow, optionally for one industry."""
    return [
        TemplateSummary.of(t) for t in TEMPLATES if industry is None or t.industry == industry
    ]


@router.get("/templates/{template_id}", response_model=WorkflowTemplate)
def get_workflow_template(template_id: str) -> WorkflowTemplate:
    """One template: its workflow, schemas, sample output and recommended models."""
    return _template(template_id)


@router.post(
    "/templates/{template_id}/install",
    response_model=InstallResult,
    status_code=201,
    dependencies=[require("workflows:write")],
)
def install_workflow_template(
    template_id: str, body: InstallRequest | None = None
) -> InstallResult:
    """Save the template as a workflow definition and register its extraction schemas."""
    template = _template(template_id)
    try:
        return install_template(template, name=body.name if body else None)
    except InstallError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
