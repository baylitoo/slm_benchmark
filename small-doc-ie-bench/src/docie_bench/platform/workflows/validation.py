"""Checks a workflow spec beyond its pydantic shape: unique step ids, params
known to the step catalog, and ``{{steps.<id>...}}`` refs to earlier steps only."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ValidationError

from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.step_catalog import STEPS_BY_KIND, StepParam

# Names that would collide with sibling routes under /v1/workflows/.
RESERVED_NAMES = frozenset({"runs", "schedules", "steps", "validate"})

_STEP_REF = re.compile(r"\{\{\s*steps\.([A-Za-z0-9_]+)")


class ValidationIssue(BaseModel):
    path: str
    message: str


class ValidationReport(BaseModel):
    valid: bool
    errors: list[ValidationIssue]


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _type_error(param: StepParam, value: Any) -> str | None:
    if param.type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        return "must be an integer"
    if param.type == "boolean" and not isinstance(value, bool):
        return "must be true or false"
    if param.type == "string_list" and not (
        isinstance(value, list) and all(isinstance(v, str) for v in value)
    ):
        return "must be a list of strings"
    if param.type in ("string", "text", "template") and not isinstance(value, str):
        return "must be a string"
    if param.type == "select" and value not in param.options:
        return f"must be one of {', '.join(param.options)}"
    return None


def _spec_issues(spec: WorkflowSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if spec.name in RESERVED_NAMES:
        issues.append(ValidationIssue(path="name", message=f"{spec.name!r} is a reserved name"))
    seen: set[str] = set()
    for index, step in enumerate(spec.steps):
        where = f"steps[{index}]"
        if step.id in seen:
            issues.append(
                ValidationIssue(path=f"{where}.id", message=f"duplicate step id {step.id!r}")
            )
        info = STEPS_BY_KIND[step.kind]
        known = {p.name: p for p in info.params}
        for param in info.params:
            if param.required and step.params.get(param.name) in (None, "", []):
                issues.append(
                    ValidationIssue(
                        path=f"{where}.params.{param.name}", message="is required"
                    )
                )
        for key, value in step.params.items():
            spec_param = known.get(key)
            if spec_param is None:
                issues.append(
                    ValidationIssue(
                        path=f"{where}.params.{key}",
                        message=f"unknown param for a {step.kind} step",
                    )
                )
                continue
            if value is None:
                continue
            error = _type_error(spec_param, value)
            if error:
                issues.append(ValidationIssue(path=f"{where}.params.{key}", message=error))
        for text in _strings(step.params):
            for ref in _STEP_REF.findall(text):
                if ref == step.id:
                    message = f"step {step.id!r} cannot reference its own output"
                elif ref not in seen:
                    message = f"{{{{steps.{ref}}}}} does not name an earlier step"
                else:
                    continue
                issues.append(ValidationIssue(path=f"{where}.params", message=message))
        seen.add(step.id)
    return issues


def validate_workflow(payload: dict[str, Any]) -> tuple[WorkflowSpec | None, ValidationReport]:
    """Parse and check ``payload``; the spec is None when its shape is invalid."""
    try:
        spec = WorkflowSpec.model_validate(payload)
    except ValidationError as exc:
        issues = [
            ValidationIssue(
                path=".".join(str(part) for part in err["loc"]) or "(root)", message=err["msg"]
            )
            for err in exc.errors()
        ]
        return None, ValidationReport(valid=False, errors=issues)
    issues = _spec_issues(spec)
    return spec, ValidationReport(valid=not issues, errors=issues)
