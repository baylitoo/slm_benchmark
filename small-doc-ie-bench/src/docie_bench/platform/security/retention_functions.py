"""Inngest cron for the daily retention purge (worker role)."""

from __future__ import annotations

import asyncio
from typing import Any

import inngest

from docie_bench.inngest.client import inngest_client


@inngest_client.create_function(
    fn_id="security-retention-purge",
    trigger=inngest.TriggerCron(cron="30 3 * * *"),
)
async def retention_purge_job(ctx: inngest.Context) -> dict[str, Any]:
    """Daily sweep: apply every tenant's retention rules (legal holds skipped)."""
    from docie_bench.platform.security.retention import run_scheduled_purge

    async def _purge() -> dict[str, Any]:
        return await asyncio.to_thread(run_scheduled_purge)

    return await ctx.step.run("retention-purge", _purge)


retention_functions = [retention_purge_job]
