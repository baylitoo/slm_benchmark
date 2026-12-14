"""Durable document batches: one Inngest run per job, one memoized step per file."""

from __future__ import annotations

from typing import Any

import inngest

from docie_bench.inngest.client import inngest_client
from docie_bench.platform.documents import batch_runner, batch_store

BATCH_REQUESTED_EVENT = "documents/batch.requested"


@inngest_client.create_function(
    fn_id="documents-batch",
    trigger=inngest.TriggerEvent(event=BATCH_REQUESTED_EVENT),
    # Steps run at most this many at a time per tenant, across all its jobs.
    concurrency=[
        inngest.Concurrency(limit=batch_runner.batch_concurrency(), key="event.data.tenant_id")
    ],
    # File errors are recorded on their rows, never raised; a retry only
    # covers a crashed worker, and memoized files are not re-run.
    retries=2,
)
async def documents_batch_job(ctx: inngest.Context) -> dict[str, Any]:
    """Event ``data``: ``job_id`` and ``tenant_id``. Files live in the job's rows."""
    job_id = str((ctx.event.data or {}).get("job_id") or "")

    async def _start() -> list[int]:
        batch_store.mark_job_running(job_id)
        return batch_store.pending_positions(job_id)

    positions: list[int] = await ctx.step.run("positions", _start)
    width = batch_runner.batch_concurrency()
    for start in range(0, len(positions), width):
        chunk = positions[start : start + width]

        def _step(position: int) -> Any:
            async def _one() -> dict[str, Any]:
                return await batch_runner.process_item(job_id, position)

            return lambda: ctx.step.run(f"file-{position}", _one)

        await ctx.group.parallel(tuple(_step(p) for p in chunk))

    async def _settle() -> str:
        final = batch_store.settle_job(job_id)
        return str(final["status"]) if final else "missing"

    status = await ctx.step.run("settle", _settle)
    return {"job_id": job_id, "status": status}


batch_functions = [documents_batch_job]
