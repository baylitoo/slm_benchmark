"""Run a ``WorkflowSpec`` as a dependency graph.

``execute`` is pure orchestration: the step runners (one per step kind) do
the I/O, so it is tested with fakes. Each step's params are rendered against
``{"input": ..., "steps": {<id>: {"output": ...}}}`` first:

* a string that is exactly ``{{ path }}`` becomes the referenced value (its
  type kept, so a whole parsed document can flow into the next step);
* ``{{ path }}`` inside a longer string is interpolated (non-strings as JSON).

Paths are dotted names and list indexes (``steps.parse.output.pages.0``);
nothing is evaluated.

Order. ``needs`` makes the steps a graph (``graph.dependency_map``). The run
advances in waves: every step whose dependencies are all settled starts
together, and the next wave starts when the whole wave is back. A spec
without ``needs`` is a chain, one step per wave, exactly the listed order.

Whether a ready step runs, in this order:

1. Join rule, for a step with explicit ``needs``: it runs if the list is
   empty, or at least one dependency succeeded and none failed. It is skipped
   when every dependency was skipped. Without ``needs`` the previous step only
   gives the order: the step runs even if that one was skipped.
2. It is skipped when its params or its ``when`` read the output of a skipped
   step (a condition's branch expressions excepted: such a branch is false).
3. ``when`` (see ``conditions``): false, or a reference that does not resolve,
   skips the step. A condition whose values cannot be compared fails it.
4. In a dry run, a step that writes outside the platform is skipped with
   ``{"simulated": true, "would_send": <params, secrets masked>}`` as output.

Two kinds run here, without a runner (``logic_steps``). ``condition`` evaluates
its branch expressions unrendered, so a value never changes their shape.
``delay`` waits through ``sleep`` when the runtime has a durable one (Inngest's
``step.sleep``), else in-process for short waits only; a dry run does not wait.

The run fails on the first failed step: steps of the same wave finish and are
recorded, nothing later starts. A malformed graph or ``when`` fails the run
before any step runs.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import importlib
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Final, Protocol

from docie_bench.platform.workflows import conditions, logic_steps
from docie_bench.platform.workflows.contracts import (
    RunRecord,
    StepResult,
    StepSpec,
    WorkflowSpec,
)
from docie_bench.platform.workflows.dry_run import (
    external_write_kinds,
    mask_secrets,
    writes_external,
)
from docie_bench.platform.workflows.graph import GraphError, dependency_map

SKIPPED: Final = "skipped"
_STEP_REF = re.compile(r"\{\{\s*steps\.([A-Za-z0-9_-]+)")
_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+)*)\s*\}\}")
_MAX_ERROR_CHARS = 2000


class StepError(Exception):
    """A step failed in a way worth showing the user verbatim."""


StepRunner = Callable[[dict[str, Any]], Awaitable[Any]]
Runners = Mapping[str, StepRunner]
StepWrapper = Callable[[str, Callable[[], Awaitable[dict[str, Any]]]], Awaitable[Any]]
StepCall = Callable[[], Awaitable[Any]]
# Runs the steps of one wave together and returns their results in order.
StepBatch = Callable[[tuple[StepCall, ...]], Awaitable[Sequence[Any]]]
# Waits ``seconds`` under a step id, surviving a restart of the worker.
StepSleep = Callable[[str, float], Awaitable[None]]
# The durable sleep of the runtime driving this run, when ``execute`` gets none.
durable_sleep: ContextVar[StepSleep | None] = ContextVar("workflow_durable_sleep", default=None)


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


def _context(inputs: dict[str, Any], steps: Sequence[StepResult]) -> dict[str, Any]:
    return {
        "input": inputs,
        "steps": {s.id: {"output": s.output} for s in steps if s.status == "succeeded"},
    }


async def run_step(
    step: StepSpec, inputs: dict[str, Any], done: Sequence[StepResult], runners: Runners
) -> dict[str, Any]:
    """One step as a JSON-safe ``StepResult`` dump; never raises."""
    started = utcnow()
    try:
        context = _context(inputs, done)
        if step.kind == "condition":

            def lookup(path: str) -> Any:
                try:
                    return _resolve(path, context)
                except StepError as exc:
                    raise LookupError(path) from exc

            output = logic_steps.choose_branch(step.params, lookup)
        else:
            runner = runners.get(step.kind)
            if runner is None:
                raise StepError(f"no runner for step kind '{step.kind}'")
            output = await runner(render(step.params, context))
        result = StepResult(
            id=step.id, status="succeeded", output=output, started_at=started, finished_at=utcnow()
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes the step's error
        known = isinstance(exc, StepError | logic_steps.LogicError)
        message = str(exc) if known else f"{type(exc).__name__}: {exc}"
        result = StepResult(
            id=step.id,
            status="failed",
            error=message[:_MAX_ERROR_CHARS],
            started_at=started,
            finished_at=utcnow(),
        )
    return result.model_dump(mode="json")


def _delay_call(
    step: StepSpec,
    inputs: dict[str, Any],
    done: Sequence[StepResult],
    wrap_step: StepWrapper | None,
    sleep: StepSleep | None,
    dry_run: bool,
) -> StepCall:
    """A ``delay`` step: plan the wait, wait, record. The wait itself is never
    inside a memoized step, so a durable runtime can suspend the run on it."""

    async def memo(name: str, fn: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        found = await (fn() if wrap_step is None else wrap_step(name, fn))
        return dict(found)

    async def plan() -> dict[str, Any]:
        planned: dict[str, Any] = {"started_at": utcnow().isoformat()}
        try:
            params = render(step.params, _context(inputs, done))
            seconds = logic_steps.delay_seconds(params)
            if not dry_run and sleep is None and seconds > logic_steps.IN_PROCESS_MAX_DELAY_SECONDS:
                limit = int(logic_steps.IN_PROCESS_MAX_DELAY_SECONDS)
                raise StepError(
                    f"delays longer than {limit} s need the queue: this run is executing "
                    f"in-process, start it with Inngest configured to wait {params['duration']}"
                )
            planned.update(duration=str(params["duration"]).strip(), seconds=seconds)
        except (StepError, logic_steps.LogicError) as exc:
            planned["error"] = str(exc)
        return planned

    async def call() -> dict[str, Any]:
        planned = await memo(f"step-{step.id}-start", plan)
        started = dt.datetime.fromisoformat(planned["started_at"])
        error = planned.get("error")
        if error is None and not dry_run:
            if sleep is not None:
                await sleep(f"step-{step.id}-sleep", float(planned["seconds"]))
            else:
                await asyncio.sleep(float(planned["seconds"]))

        async def finish() -> dict[str, Any]:
            if error is not None:
                result = _failed(step.id, str(error)).model_copy(update={"started_at": started})
            else:
                output = {"duration": planned["duration"], "seconds": planned["seconds"]}
                result = StepResult(
                    id=step.id,
                    status="succeeded",
                    output={**output, "simulated": True} if dry_run else output,
                    reason="dry run: the delay was not waited" if dry_run else None,
                    started_at=started,
                    finished_at=utcnow(),
                )
            return result.model_dump(mode="json")

        return await memo(f"step-{step.id}", finish)

    return call


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def _failed(step_id: str, message: str) -> StepResult:
    now = utcnow()
    return StepResult(
        id=step_id,
        status="failed",
        error=message[:_MAX_ERROR_CHARS],
        started_at=now,
        finished_at=now,
    )


def _skipped(step_id: str, reason: str, output: Any = None) -> StepResult:
    now = utcnow()
    return StepResult(
        id=step_id, status=SKIPPED, reason=reason, output=output, started_at=now, finished_at=now
    )


def _names(ids: Sequence[str]) -> str:
    return ", ".join(f"'{i}'" for i in ids)


def settle(
    step: StepSpec,
    needs: Sequence[str],
    condition: conditions.Node | None,
    inputs: dict[str, Any],
    settled: Mapping[str, StepResult],
    *,
    simulate: bool = False,
) -> StepResult | None:
    """The step's outcome when it must not run (skipped, or failed on its
    condition); None when it runs. ``simulate``: a dry run's external write."""
    # Implicit order (no ``needs``) is ordering only, never a reason to skip.
    statuses = [settled[n].status for n in needs] if step.needs is not None else []
    if statuses and all(status == SKIPPED for status in statuses):
        return _skipped(step.id, f"every step it needs was skipped ({_names(needs)})")
    if "failed" in statuses or (statuses and "succeeded" not in statuses):
        blocking = [n for n in needs if settled[n].status != "succeeded"]
        return _skipped(step.id, f"a step it needs did not succeed ({_names(blocking)})")

    skipped = {sid for sid, outcome in settled.items() if outcome.status == SKIPPED}
    # A condition's branch expressions are exempt: one that reads a skipped
    # step is false, and another branch or the default is taken.
    params = {} if step.kind == "condition" else step.params
    texts = [*_strings(params), step.when or ""]
    read = sorted({ref for text in texts for ref in _STEP_REF.findall(text)} & skipped)
    if read:
        return _skipped(step.id, f"it reads the output of skipped step {_names(read)}")

    context = _context(inputs, list(settled.values()))
    if condition is not None:
        values: dict[str, Any] = {}
        for path in conditions.references(condition):
            try:
                values[path] = _resolve(path, context)
            except StepError:
                return _skipped(
                    step.id, f"condition not evaluated: {{{{{path}}}}} has no value ({step.when})"
                )
        try:
            met = conditions.evaluate(condition, values.__getitem__)
        except conditions.ConditionError as exc:
            return _failed(step.id, f"condition '{step.when}': {exc}")
        if not met:
            return _skipped(step.id, f"condition not met: {step.when}")

    if simulate:
        try:
            would_send = mask_secrets(render(step.params, context))
        except StepError as exc:
            return _failed(step.id, str(exc))
        return _skipped(
            step.id,
            "dry run: this step writes outside the platform, so it was not sent",
            {"simulated": True, "would_send": would_send},
        )
    return None


def _call(
    step: StepSpec,
    inputs: dict[str, Any],
    done: Sequence[StepResult],
    runners: Runners,
    wrap_step: StepWrapper | None,
    sleep: StepSleep | None = None,
    dry_run: bool = False,
) -> StepCall:
    if step.kind == "delay":
        return _delay_call(step, inputs, done, wrap_step, sleep, dry_run)

    async def call() -> dict[str, Any]:
        return await run_step(step, inputs, done, runners)

    if wrap_step is None:
        return call
    return lambda: wrap_step(f"step-{step.id}", call)


async def _together(calls: tuple[StepCall, ...]) -> Sequence[Any]:
    return await asyncio.gather(*(call() for call in calls))


async def execute(
    spec: WorkflowSpec,
    inputs: dict[str, Any],
    runners: Runners,
    *,
    record: RunRecord | None = None,
    wrap_step: StepWrapper | None = None,
    run_batch: StepBatch | None = None,
    sleep: StepSleep | None = None,
    on_update: Callable[[RunRecord], Awaitable[None] | None] | None = None,
    is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    dry_run: bool | None = None,
) -> RunRecord:
    """Run ``spec`` in dependency order, stopping at the first failure.

    ``wrap_step`` lets a durable runtime memoize each step (Inngest's
    ``step.run``) and ``run_batch`` start a wave's steps together (default:
    ``asyncio.gather``); ``sleep`` is the durable wait of ``delay`` steps
    (default: ``durable_sleep``, else in-process and capped);
    ``on_update`` persists progress after every wave;
    ``is_cancelled`` is checked before every wave. ``dry_run`` defaults to the
    record's own flag.
    """
    base = record or RunRecord(
        id="local", workflow=spec.name, status="queued", trigger="manual", created_at=utcnow()
    )
    if dry_run is None:
        dry_run = base.dry_run
    if sleep is None:
        sleep = durable_sleep.get()
    run = base.model_copy(
        update={"status": "running", "input": inputs, "steps": [], "dry_run": dry_run}
    )

    async def publish() -> None:
        if on_update is not None:
            maybe = on_update(run)
            if maybe is not None:
                await maybe

    async def finish(status: str) -> RunRecord:
        nonlocal run
        run = run.model_copy(update={"status": status, "finished_at": utcnow()})
        await publish()
        return run

    await publish()
    parsed: dict[str, conditions.Node] = {}
    try:
        needs = dependency_map(spec)
    except GraphError as exc:
        run = run.model_copy(update={"steps": [_failed("definition", str(exc))]})
        return await finish("failed")
    for step in spec.steps:
        if step.when is None:
            continue
        try:
            parsed[step.id] = conditions.parse(step.when)
        except conditions.ConditionError as exc:
            run = run.model_copy(
                update={"steps": [_failed(step.id, f"condition '{step.when}': {exc}")]}
            )
            return await finish("failed")

    writers = external_write_kinds() if dry_run else frozenset()
    settled: dict[str, StepResult] = {}
    pending = list(spec.steps)
    while pending:
        if is_cancelled is not None and await is_cancelled():
            return await finish("cancelled")
        ready = [s for s in pending if all(n in settled for n in needs[s.id])]
        pending = [s for s in pending if s not in ready]
        done = list(run.steps)
        outcomes: dict[str, StepResult] = {}
        for step in ready:
            decided = settle(
                step,
                needs[step.id],
                parsed.get(step.id),
                inputs,
                settled,
                simulate=dry_run and writes_external(step, writers),
            )
            if decided is not None:
                outcomes[step.id] = decided
        to_run = [s for s in ready if s.id not in outcomes]
        # A step that failed on its condition stops the wave before it starts.
        if to_run and not any(o.status == "failed" for o in outcomes.values()):
            calls = tuple(
                _call(step, inputs, done, runners, wrap_step, sleep, dry_run) for step in to_run
            )
            if len(calls) == 1:
                raws: Sequence[Any] = [await calls[0]()]
            else:
                raws = await (run_batch or _together)(calls)
            # Keyed by id: a batch may hand results back in another order.
            for outcome in (StepResult.model_validate(raw) for raw in raws):
                outcomes[outcome.id] = outcome
        wave = [outcomes[s.id] for s in ready if s.id in outcomes]
        settled.update({outcome.id: outcome for outcome in wave})
        run = run.model_copy(update={"steps": [*run.steps, *wave]})
        if any(outcome.status == "failed" for outcome in wave):
            return await finish("failed")
        await publish()
    return await finish("succeeded")


class DefaultDefinitionSource:
    """Saved definitions via ``definition_store.get_workflow_spec``; None while
    that module is absent (inline specs still run)."""

    async def get(self, name: str) -> WorkflowSpec | None:
        try:
            definition_store = importlib.import_module(
                "docie_bench.platform.workflows.definition_store"
            )
        except ImportError:
            return None
        found = definition_store.get_workflow_spec(name)
        if found is None or isinstance(found, WorkflowSpec):
            return found
        return WorkflowSpec.model_validate(found)
