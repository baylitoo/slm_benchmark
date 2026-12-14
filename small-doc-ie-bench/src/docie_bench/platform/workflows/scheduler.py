"""Fires due workflow schedules: a once-a-minute Inngest cron scans
``workflow_schedules`` and sends ``workflows/run.requested`` for each due row.

All scheduling state is the ``next_fire_at`` column. A tick sends the run
event first and only then advances the slot by compare-and-set, so a worker
dying mid-fire leaves the slot due and the next tick resends it. The event
carries a per-slot id that Inngest deduplicates, so a resend or an overlapping
tick never double-fires. A missed window (worker down) fires once and resumes
from now; it never replays a backlog.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import inngest
from sqlalchemy.exc import SQLAlchemyError

from docie_bench.inngest.client import inngest_client
from docie_bench.platform.workflows import schedule_store
from docie_bench.platform.workflows.contracts import RUN_REQUESTED_EVENT, RunRequest
from docie_bench.platform.workflows.cron import parse_cron

logger = logging.getLogger("docie_bench.workflows.scheduler")


def next_fire(cron: str, timezone: str, after: dt.datetime) -> dt.datetime:
    return parse_cron(cron).next_after(after, timezone)


def run_event(
    schedule: dict[str, Any], *, tenant_id: str, trigger: str, event_id: str = ""
) -> inngest.Event:
    request = RunRequest(
        workflow=schedule["workflow"],
        input=dict(schedule.get("input") or {}),
        trigger=trigger,  # type: ignore[arg-type]
        schedule_id=schedule["id"],
    )
    return inngest.Event(
        name=RUN_REQUESTED_EVENT,
        data={**request.model_dump(mode="json"), "tenant_id": tenant_id},
        id=event_id,
    )


def slot_event_id(schedule_id: str, slot: dt.datetime) -> str:
    return f"workflow-schedule-{schedule_id}-{slot.astimezone(dt.UTC):%Y%m%dT%H%MZ}"


def due_schedules(now: dt.datetime) -> list[dict[str, Any]]:
    try:
        return schedule_store.due_rows(now)
    except SQLAlchemyError:
        logger.warning("schedule scan unavailable; tick skipped", exc_info=True)
        return []


async def fire(
    schedule: dict[str, Any], now: dt.datetime, client: inngest.Inngest | None = None
) -> str:
    """Fire one due schedule. Returns ``fired``, ``skipped`` (another tick
    owns the slot) or ``failed`` (send failed; the slot stays due)."""
    sender = client or inngest_client
    slot = schedule_store.as_utc(dt.datetime.fromisoformat(schedule["next_fire_at"]))
    assert slot is not None
    if not schedule_store.slot_is_current(schedule["id"], slot):
        return "skipped"
    event = run_event(
        schedule,
        tenant_id=schedule["tenant_id"],
        trigger="schedule",
        event_id=slot_event_id(schedule["id"], slot),
    )
    try:
        ids = list(await sender.send(event))
    except Exception as exc:  # noqa: BLE001 - any transport failure: retry next tick
        logger.warning("schedule %s: could not send run event: %s", schedule["id"], exc)
        schedule_store.record_send_error(schedule["id"], f"Could not queue run: {exc}")
        return "failed"
    upcoming = next_fire(schedule["cron"], schedule["timezone"], max(now, slot))
    if not schedule_store.claim_slot(schedule["id"], slot, upcoming):
        return "skipped"
    schedule_store.record_fired(schedule["id"], now, ids[0] if ids else None)
    return "fired"


async def tick(
    now: dt.datetime | None = None, client: inngest.Inngest | None = None
) -> dict[str, int]:
    current = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    counts = {"fired": 0, "skipped": 0, "failed": 0}
    for schedule in due_schedules(current):
        try:
            outcome = await fire(schedule, current, client)
        except Exception:  # noqa: BLE001 - one broken row never blocks the scan
            logger.exception("schedule %s: tick failed", schedule.get("id"))
            outcome = "failed"
        counts[outcome] += 1
    return counts


@inngest_client.create_function(
    fn_id="workflow-schedules-tick",
    trigger=inngest.TriggerCron(cron="* * * * *"),
    concurrency=[inngest.Concurrency(limit=1)],
)
async def workflow_schedules_tick_job(ctx: inngest.Context) -> dict[str, int]:
    """Send a run for every workflow schedule that is due."""

    async def _tick() -> dict[str, int]:
        return await tick()

    return await ctx.step.run("fire-due-schedules", _tick)
