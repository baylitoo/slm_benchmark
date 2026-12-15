"""Checks a workflow spec beyond its pydantic shape: unique step ids, params
known to the step catalog, a dependency graph (``needs``) without unknown
steps or cycles, ``{{steps.<id>...}}`` refs only to steps that run before,
well-formed ``when`` conditions, condition branches (unique names, valid
expressions, steps joining a branch that exists) and delay durations."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ValidationError

from docie_bench.platform import egress
from docie_bench.platform.workflows import conditions, logic_steps
from docie_bench.platform.workflows.contracts import StepSpec, WorkflowSpec
from docie_bench.platform.workflows.step_catalog import STEPS_BY_KIND, StepParam

# Names that would collide with sibling routes under /v1/workflows/.
RESERVED_NAMES = frozenset(
    {"assistant", "connectors", "runs", "schedules", "steps", "templates", "triggers", "validate"}
)

_STEP_REF = re.compile(r"\{\{\s*steps\.([A-Za-z0-9_-]+)")
# Same path syntax as the executor's renderer.
_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+)*)\s*\}\}")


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
    if param.type in ("string", "text", "template", "duration") and not isinstance(value, str):
        return "must be a string"
    if param.type == "branches" and not isinstance(value, list):
        return "must be a list of branches"
    if param.type == "select" and value not in param.options:
        return f"must be one of {', '.join(param.options)}"
    return None


def resolve_needs(spec: WorkflowSpec) -> dict[str, list[str]]:
    """Each step's dependencies with the implicit ones made explicit: a step
    without ``needs`` runs after the step listed before it."""
    resolved: dict[str, list[str]] = {}
    previous: str | None = None
    for step in spec.steps:
        if step.needs is None:
            needs = [previous] if previous is not None else []
        else:
            needs = list(step.needs)
        resolved.setdefault(step.id, needs)
        previous = step.id
    return resolved


def in_run_order(spec: WorkflowSpec) -> WorkflowSpec:
    """``spec`` with its steps listed so that each comes after the steps it
    needs. A spec already in that order is returned as is; otherwise every
    step gets explicit ``needs`` (the implicit ones depend on the order) and
    the steps are sorted, keeping the listed order wherever it is free. The
    graph must be valid (no unknown step, no cycle)."""
    needs = resolve_needs(spec)
    position = {step.id: index for index, step in enumerate(spec.steps)}
    if all(position[n] < position[sid] for sid, deps in needs.items() for n in deps):
        return spec
    placed: list[str] = []
    while len(placed) < len(spec.steps):
        placed.append(
            next(
                step.id
                for step in spec.steps
                if step.id not in placed and all(n in placed for n in needs[step.id])
            )
        )
    by_id = {step.id: step for step in spec.steps}
    steps = [by_id[sid].model_copy(update={"needs": needs[sid]}) for sid in placed]
    return spec.model_copy(update={"steps": steps})


def _on_cycle(needs: dict[str, list[str]]) -> set[str]:
    """Ids that can never start because they sit on a dependency cycle."""
    pending = {sid: {n for n in deps if n in needs} for sid, deps in needs.items()}
    ready = [sid for sid, deps in pending.items() if not deps]
    done: set[str] = set()
    while ready:
        current = ready.pop()
        done.add(current)
        for sid, deps in pending.items():
            if current in deps:
                deps.discard(current)
                if not deps and sid not in done:
                    ready.append(sid)
    blocked = set(needs) - done

    def reaches_itself(start: str) -> bool:
        stack, seen = [n for n in needs[start] if n in blocked], set()
        while stack:
            node = stack.pop()
            if node == start:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(n for n in needs[node] if n in blocked)
        return False

    return {sid for sid in blocked if reaches_itself(sid)}


def _ancestors(needs: dict[str, list[str]], step_id: str) -> set[str]:
    seen: set[str] = set()
    stack = [n for n in needs.get(step_id, []) if n in needs]
    while stack:
        node = stack.pop()
        if node not in seen and node != step_id:
            seen.add(node)
            stack.extend(n for n in needs[node] if n in needs)
    return seen


def _when_issues(when: str) -> list[str]:
    if not when.strip():
        return ["is empty; remove it or reference a value such as {{input.flag}}"]
    templates = _TEMPLATE.findall(when)
    if when.count("{{") != len(templates) or when.count("}}") != len(templates):
        return ["has a malformed {{...}} reference"]
    if not templates:
        return ["must reference a value, e.g. {{steps.check.output.verdict}} == allow"]
    try:
        conditions.parse(when)
    except conditions.ConditionError as exc:
        return [str(exc)]
    return []


def _logic_issues(step: StepSpec, where: str) -> list[ValidationIssue]:
    """A condition step's branches, a delay step's literal duration."""
    if step.kind == "condition" and isinstance(step.params.get("branches"), list):
        return [
            ValidationIssue(path=f"{where}.params.{path}", message=message)
            for path, message in logic_steps.branch_issues(step.params)
        ]
    duration = step.params.get("duration")
    if step.kind == "delay" and isinstance(duration, str) and duration and "{{" not in duration:
        try:
            logic_steps.delay_seconds(step.params)
        except logic_steps.LogicError as exc:
            return [ValidationIssue(path=f"{where}.params.duration", message=str(exc))]
    return []


def _branch_issues(when: str, by_id: dict[str, StepSpec]) -> list[str]:
    """Branches a ``when`` joins that the condition step does not have."""
    try:
        node = conditions.parse(when)
    except conditions.ConditionError:
        return []
    messages = []
    for step_id, branch in logic_steps.branch_targets(node):
        source = by_id.get(step_id)
        if source is None or source.kind != "condition":
            continue
        names = logic_steps.branch_names(source.params)
        if branch not in names:
            messages.append(
                f"{branch!r} is not a branch of {step_id!r} (its branches: {', '.join(names)})"
            )
    return messages


def _spec_issues(spec: WorkflowSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if spec.name in RESERVED_NAMES:
        issues.append(ValidationIssue(path="name", message=f"{spec.name!r} is a reserved name"))
    needs = resolve_needs(spec)
    cyclic = _on_cycle(needs)
    seen: set[str] = set()
    by_id: dict[str, StepSpec] = {}
    for step in spec.steps:
        by_id.setdefault(step.id, step)
    for index, step in enumerate(spec.steps):
        where = f"steps[{index}]"
        if step.id in seen:
            issues.append(
                ValidationIssue(path=f"{where}.id", message=f"duplicate step id {step.id!r}")
            )
        for position, need in enumerate(step.needs or []):
            if need == step.id:
                message = f"step {step.id!r} cannot depend on itself"
            elif need not in needs:
                message = f"{need!r} is not a step of this workflow"
            elif need in (step.needs or [])[:position]:
                message = f"{need!r} is listed twice"
            else:
                continue
            issues.append(ValidationIssue(path=f"{where}.needs", message=message))
        if step.id in cyclic and step.id not in (step.needs or []):
            issues.append(
                ValidationIssue(
                    path=f"{where}.needs",
                    message=f"step {step.id!r} is part of a dependency cycle",
                )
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
        issues.extend(_logic_issues(step, where))
        if step.when is not None:
            issues.extend(
                ValidationIssue(path=f"{where}.when", message=message)
                for message in [*_when_issues(step.when), *_branch_issues(step.when, by_id)]
            )
        # A duplicate id shares the first occurrence's graph position.
        upstream = _ancestors(needs, step.id) if step.id not in seen else set()
        sources = [(f"{where}.params", text) for text in _strings(step.params)]
        if step.when:
            sources.append((f"{where}.when", step.when))
        for path, text in sources:
            for ref in _STEP_REF.findall(text):
                if ref == step.id:
                    message = f"step {step.id!r} cannot reference its own output"
                elif ref not in upstream:
                    message = f"{{{{steps.{ref}}}}} does not name an earlier step"
                else:
                    continue
                issues.append(ValidationIssue(path=path, message=message))
        seen.add(step.id)
    return issues


# Params a runner may fetch or call as a URL.
_URL_PARAMS = {("http", "url"), ("parse", "document"), ("embed", "input"), ("extract", "input")}


def egress_issues(spec: WorkflowSpec) -> list[ValidationIssue]:
    """Literal outbound URLs in step params that the egress policy refuses.
    A templated URL is only known, and checked, when the step runs."""
    issues: list[ValidationIssue] = []
    for index, step in enumerate(spec.steps):
        for key, value in step.params.items():
            if not isinstance(value, str) or "{{" in value:
                continue
            url = value.strip()
            outbound = (step.kind, key) in _URL_PARAMS
            if not outbound or not url.lower().startswith(("http://", "https://")):
                continue
            if any(c.isspace() for c in url):
                continue
            try:
                egress.check_url(url)
            except egress.EgressError as exc:
                issues.append(
                    ValidationIssue(
                        path=f"steps[{index}].params.{key}",
                        message=f"is not an allowed destination: {exc}",
                    )
                )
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
