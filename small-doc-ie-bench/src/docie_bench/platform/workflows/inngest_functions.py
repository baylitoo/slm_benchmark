"""Durable workflow runs: one Inngest function, one ``step.run`` per step;
steps that do not depend on each other are scheduled together, and a ``delay``
step is a ``step.sleep``: the run is suspended, no worker waits."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import inngest

from docie_bench.inngest.client import inngest_client
from docie_bench.platform.workflows import run_store, runs_service
from docie_bench.platform.workflows.contracts import RUN_REQUESTED_EVENT, RunRequest, WorkflowSpec
from docie_bench.platform.workflows.executor import durable_sleep


@inngest_client.create_function(
    fn_id="workflow-run",
    trigger=inngest.TriggerEvent(event=RUN_REQUESTED_EVENT),
    # Step failures are recorded on the run, never raised; a retry only
    # covers a crashed worker, and memoized steps are not re-run.
    retries=2,
)
async def run_workflow_job(ctx: inngest.Context) -> dict[str, Any]:
    """Run one workflow.

    Event ``data``: a ``RunRequest`` plus optional ``run_id`` (the API creates
    the run row first; a scheduler event without one gets a row here),
    ``spec`` (an inline ``WorkflowSpec``), ``tenant_id`` and ``dry_run``.
    """
    data: dict[str, Any] = dict(ctx.event.data or {})
    request = RunRequest.model_validate(data)

    async def _prepare() -> dict[str, Any]:
        run_id = data.get("run_id")
        if not run_id:
            run_id = run_store.create_run(
                workflow=request.workflow,
                inputs=request.input,
                trigger=request.trigger,
                tenant_id=str(data.get("tenant_id") or "system"),
                schedule_id=request.schedule_id,
                dry_run=request.dry_run,
            ).id
        spec = await runs_service.resolve_spec(request.workflow, data.get("spec"))
        return {"run_id": run_id, "spec": spec.model_dump(mode="json") if spec else None}

    prepared = await ctx.step.run("prepare", _prepare)
    run_id = str(prepared["run_id"])
    if prepared["spec"] is None:
        async def _unresolved() -> str:
            runs_service.fail_unresolved(run_id, f"workflow '{request.workflow}' is not defined")
            return "failed"

        await ctx.step.run("unresolved", _unresolved)
        return {"run_id": run_id, "status": "failed"}

    spec = WorkflowSpec.model_validate(prepared["spec"])

    async def wrap(step_id: str, fn: Any) -> Any:
        return await ctx.step.run(step_id, fn)

    async def together(calls: tuple[Any, ...]) -> Sequence[Any]:
        # Each call is one ``step.run``; the group lets the server schedule
        # them concurrently. ``run_step`` never raises, so one failing step
        # cannot abort its siblings.
        return await ctx.group.parallel(calls)

    async def sleep(step_id: str, seconds: float) -> None:
        await ctx.step.sleep(step_id, dt.timedelta(seconds=seconds))

    token = durable_sleep.set(sleep)
    try:
        final = await runs_service.drive_run(run_id, spec, wrap_step=wrap, run_batch=together)
    finally:
        durable_sleep.reset(token)
    return {"run_id": run_id, "status": final.status if final else "missing"}


workflow_functions = [run_workflow_job]
