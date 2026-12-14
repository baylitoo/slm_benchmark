"""Glue between the executor, the run store and the step runners.

Both the Inngest function and the in-process fallback call ``drive_run``, so
a run behaves the same whichever path started it.
"""

from __future__ import annotations

import asyncio
from typing import Any

from docie_bench.platform.workflows import run_store
from docie_bench.platform.workflows.contracts import RunRecord, WorkflowSpec
from docie_bench.platform.workflows.executor import (
    DefaultDefinitionSource,
    DefinitionSource,
    Runners,
    StepBatch,
    StepWrapper,
    execute,
    utcnow,
)
from docie_bench.platform.workflows.run_models import StepOutcome, WorkflowRun

_definitions: DefinitionSource = DefaultDefinitionSource()


def definition_source() -> DefinitionSource:
    return _definitions


def set_definition_source(source: DefinitionSource) -> None:
    global _definitions
    _definitions = source


async def resolve_spec(name: str, inline: dict[str, Any] | None) -> WorkflowSpec | None:
    if inline is not None:
        return WorkflowSpec.model_validate(inline)
    return await _definitions.get(name)


def fail_unresolved(run_id: str, message: str) -> WorkflowRun | None:
    record = run_store.get_run(run_id)
    if record is None:
        return None
    now = utcnow()
    failed = record.model_copy(
        update={
            "status": "failed",
            "finished_at": now,
            "steps": [
                StepOutcome(
                    id="definition", status="failed", error=message, started_at=now, finished_at=now
                )
            ],
        }
    )
    return run_store.save_progress(failed)


async def drive_run(
    run_id: str,
    spec: WorkflowSpec,
    runners: Runners | None = None,
    *,
    wrap_step: StepWrapper | None = None,
    run_batch: StepBatch | None = None,
) -> WorkflowRun | None:
    """Run ``spec`` for the stored run; its ``dry_run`` flag comes from the row."""
    record = await asyncio.to_thread(run_store.get_run, run_id)
    if record is None or record.status in run_store.TERMINAL:
        return record
    if runners is None:
        from docie_bench.platform.workflows.step_runners import build_runners

        owner = await asyncio.to_thread(run_store.get_owner, run_id)
        runners = build_runners(tenant_id=owner)

    async def persist(update: RunRecord) -> None:
        await asyncio.to_thread(run_store.save_progress, update)

    async def cancelled() -> bool:
        return await asyncio.to_thread(run_store.get_status, run_id) == "cancelled"

    final = await execute(
        spec,
        record.input,
        runners,
        record=record,
        wrap_step=wrap_step,
        run_batch=run_batch,
        on_update=persist,
        is_cancelled=cancelled,
    )
    # A cancel that landed during the last step wins over its outcome.
    return await asyncio.to_thread(run_store.get_run, run_id) or final
