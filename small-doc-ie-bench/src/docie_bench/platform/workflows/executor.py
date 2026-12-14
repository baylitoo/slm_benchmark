"""Run a ``WorkflowSpec`` step by step.

``execute`` is pure orchestration: the step runners (one per step kind) do
the I/O, so it is tested with fakes. Each step's params are rendered against
``{"input": ..., "steps": {<id>: {"output": ...}}}`` first:

* a string that is exactly ``{{ path }}`` becomes the referenced value (its
  type kept, so a whole parsed document can flow into the next step);
* ``{{ path }}`` inside a longer string is interpolated (non-strings as JSON).

Paths are dotted names and list indexes (``steps.parse.output.pages.0``);
nothing is evaluated.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from docie_bench.platform.workflows.contracts import (
    RunRecord,
    StepResult,
    StepSpec,
    WorkflowSpec,
)

_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+)*)\s*\}\}")
_MAX_ERROR_CHARS = 2000


class StepError(Exception):
    """A step failed in a way worth showing the user verbatim."""


StepRunner = Callable[[dict[str, Any]], Awaitable[Any]]
Runners = Mapping[str, StepRunner]
StepWrapper = Callable[[str, Callable[[], Awaitable[dict[str, Any]]]], Awaitable[Any]]


class DefinitionSource(Protocol):
    async def get(self, name: str) -> WorkflowSpec | None: ...


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _resolve(path: str, context: Mapping[str, Any]) -> Any:
    current: Any = context
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise StepError(f"template '{{{{{path}}}}}' does not resolve (no '{part}')")
    return current


def render(value: Any, context: Mapping[str, Any]) -> Any:
    """Render ``{{ path }}`` templates in every string inside ``value``."""
    if isinstance(value, str):
        whole = _TEMPLATE.fullmatch(value.strip())
        if whole:
            return _resolve(whole.group(1), context)

        def interpolate(match: re.Match[str]) -> str:
            found = _resolve(match.group(1), context)
            return found if isinstance(found, str) else json.dumps(found, default=str)

        return _TEMPLATE.sub(interpolate, value)
    if isinstance(value, dict):
        return {key: render(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [render(item, context) for item in value]
    return value


def _context(inputs: dict[str, Any], steps: list[StepResult]) -> dict[str, Any]:
    return {
        "input": inputs,
        "steps": {s.id: {"output": s.output} for s in steps if s.status == "succeeded"},
    }


async def run_step(
    step: StepSpec, inputs: dict[str, Any], done: list[StepResult], runners: Runners
) -> dict[str, Any]:
    """One step as a JSON-safe ``StepResult`` dump; never raises."""
    started = utcnow()
    try:
        runner = runners.get(step.kind)
        if runner is None:
            raise StepError(f"no runner for step kind '{step.kind}'")
        params = render(step.params, _context(inputs, done))
        output = await runner(params)
        result = StepResult(
            id=step.id, status="succeeded", output=output, started_at=started, finished_at=utcnow()
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes the step's error
        message = str(exc) if isinstance(exc, StepError) else f"{type(exc).__name__}: {exc}"
        result = StepResult(
            id=step.id,
            status="failed",
            error=message[:_MAX_ERROR_CHARS],
            started_at=started,
            finished_at=utcnow(),
        )
    return result.model_dump(mode="json")


async def execute(
    spec: WorkflowSpec,
    inputs: dict[str, Any],
    runners: Runners,
    *,
    record: RunRecord | None = None,
    wrap_step: StepWrapper | None = None,
    on_update: Callable[[RunRecord], Awaitable[None] | None] | None = None,
    is_cancelled: Callable[[], Awaitable[bool]] | None = None,
) -> RunRecord:
    """Run ``spec``'s steps in order, stopping at the first failure.

    ``wrap_step`` lets a durable runtime memoize each step (Inngest's
    ``step.run``); ``on_update`` persists progress; ``is_cancelled`` is
    checked before every step.
    """
    run = record or RunRecord(
        id="local", workflow=spec.name, status="queued", trigger="manual", created_at=utcnow()
    )
    run = run.model_copy(update={"status": "running", "input": inputs, "steps": []})

    async def publish() -> None:
        if on_update is not None:
            maybe = on_update(run)
            if maybe is not None:
                await maybe

    await publish()
    for step in spec.steps:
        if is_cancelled is not None and await is_cancelled():
            run = run.model_copy(update={"status": "cancelled", "finished_at": utcnow()})
            await publish()
            return run
        done = list(run.steps)

        async def call(step: StepSpec = step, done: list[StepResult] = done) -> dict[str, Any]:
            return await run_step(step, inputs, done, runners)

        raw = await (wrap_step(f"step-{step.id}", call) if wrap_step else call())
        result = StepResult.model_validate(raw)
        run = run.model_copy(update={"steps": [*run.steps, result]})
        if result.status == "failed":
            run = run.model_copy(update={"status": "failed", "finished_at": utcnow()})
            await publish()
            return run
        await publish()
    run = run.model_copy(update={"status": "succeeded", "finished_at": utcnow()})
    await publish()
    return run


class DefaultDefinitionSource:
    """Saved definitions from ``definition_store`` when that module exists."""

    async def get(self, name: str) -> WorkflowSpec | None:
        try:
            definition_store = importlib.import_module(
                "docie_bench.platform.workflows.definition_store"
            )
        except ImportError:
            return None
        for attr in ("get_definition", "get_workflow", "load_definition", "get"):
            getter = getattr(definition_store, attr, None)
            if callable(getter):
                break
        else:
            return None
        found = getter(name)
        if isinstance(found, Awaitable):
            found = await found
        return _coerce_spec(found)


def _coerce_spec(found: Any) -> WorkflowSpec | None:
    if found is None or isinstance(found, WorkflowSpec):
        return found
    spec = getattr(found, "spec", None)
    if isinstance(spec, WorkflowSpec):
        return spec
    if isinstance(found, Mapping):
        payload = found.get("spec", found)
        return WorkflowSpec.model_validate(payload)
    if hasattr(found, "model_dump"):
        return WorkflowSpec.model_validate(found.model_dump())
    return None
