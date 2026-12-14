"""Shapes of a workflow template: a ready-made WorkflowSpec plus its schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.schemas.dynamic import DynamicSchemaSpec

Industry = Literal[
    "finance",
    "procurement",
    "logistics",
    "banking",
    "legal",
    "hr",
    "support",
    "privacy",
    "insurance",
    "productivity",
]


class TemplateInput(BaseModel):
    name: str
    description: str
    example: str = ""


class RecommendedModel(BaseModel):
    model: str
    label: str
    role: str


class WorkflowTemplate(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    title: str
    industry: Industry
    summary: str
    description: str
    inputs: list[TemplateInput] = Field(min_length=1)
    workflow: WorkflowSpec
    schemas: list[DynamicSchemaSpec] = Field(default_factory=list)
    sample_output: dict[str, Any] = Field(default_factory=dict)
    recommended_models: list[RecommendedModel] = Field(default_factory=list)


class TemplateSummary(BaseModel):
    id: str
    title: str
    industry: Industry
    summary: str
    step_kinds: list[str]
    schema_names: list[str]
    models: list[str]

    @classmethod
    def of(cls, template: WorkflowTemplate) -> TemplateSummary:
        return cls(
            id=template.id,
            title=template.title,
            industry=template.industry,
            summary=template.summary,
            step_kinds=[step.kind for step in template.workflow.steps],
            schema_names=[schema.document_type for schema in template.schemas],
            models=[m.model for m in template.recommended_models],
        )
