"""Cron schedules that trigger workflows, under /v1/workflows/schedules."""

from __future__ import annotations

import datetime as dt
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator, model_validator

from docie_bench.inngest.client import inngest_client, send_or_503
from docie_bench.permissions import require
from docie_bench.platform.workflows import schedule_store as store
from docie_bench.platform.workflows.cron import CronError, describe, get_zone, parse_cron
from docie_bench.platform.workflows.scheduler import next_fire, run_event
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])

WORKFLOW_PATTERN = r"^[a-z][a-z0-9-]{0,62}$"


class ScheduleIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    workflow: str = Field(pattern=WORKFLOW_PATTERN)
    cron: str = Field(min_length=1, max_length=128)
    timezone: str = "UTC"
    input: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True

    @field_validator("cron")
    @classmethod
    def _valid_cron(cls, value: str) -> str:
        try:
            return parse_cron(value).expression
        except CronError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("timezone")
    @classmethod
    def _valid_zone(cls, value: str) -> str:
        try:
            get_zone(value)
        except CronError as exc:
            raise ValueError(str(exc)) from exc
        return value


class ScheduleUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    workflow: str | None = Field(default=None, pattern=WORKFLOW_PATTERN)
    cron: str | None = None
    timezone: str | None = None
    input: dict[str, Any] | None = None
    enabled: bool | None = None

    @model_validator(mode="after")
    def _valid(self) -> ScheduleUpdate:
        try:
            if self.cron is not None:
                self.cron = parse_cron(self.cron).expression
            if self.timezone is not None:
                get_zone(self.timezone)
        except CronError as exc:
            raise ValueError(str(exc)) from exc
        return self


class ScheduleView(BaseModel):
    id: str
    name: str
    workflow: str
    cron: str
    timezone: str
    description: str
    input: dict[str, Any]
    enabled: bool
    next_fire_at: str | None
    last_fired_at: str | None
    last_run_id: str | None
    last_error: str | None
    created_at: str | None
    updated_at: str | None


class SchedulePreview(BaseModel):
    cron: str
    timezone: str
    description: str
    next_fire_times: list[str]


class TriggerResult(BaseModel):
    schedule_id: str
    event_ids: list[str]


def _out(record: dict[str, Any]) -> ScheduleView:
    return ScheduleView(**record, description=describe(parse_cron(record["cron"])))


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _call(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except store.ScheduleUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except store.ScheduleNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/schedules/preview", response_model=SchedulePreview)
def preview_schedule(
    _tenant: TenantDependency,
    cron: str = Query(min_length=1, max_length=128),
    timezone: str = "UTC",
    count: int = Query(default=5, ge=1, le=20),
) -> SchedulePreview:
    try:
        expr = parse_cron(cron)
        times = expr.next_n(_now(), count, get_zone(timezone))
    except CronError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SchedulePreview(
        cron=expr.expression,
        timezone=timezone,
        description=describe(expr),
        next_fire_times=[t.isoformat() for t in times],
    )


@router.get("/schedules", response_model=list[ScheduleView])
def list_schedules(tenant: TenantDependency) -> list[ScheduleView]:
    return [_out(r) for r in _call(store.list_schedules, tenant.tenant_id)]


@router.post(
    "/schedules",
    response_model=ScheduleView,
    status_code=201,
    dependencies=[require("workflows:write")],
)
def create_schedule(body: ScheduleIn, tenant: TenantDependency) -> ScheduleView:
    fields = body.model_dump()
    fields["input_json"] = fields.pop("input")
    fields["next_fire_at"] = next_fire(body.cron, body.timezone, _now()) if body.enabled else None
    return _out(_call(store.create_schedule, tenant.tenant_id, fields))


@router.get("/schedules/{schedule_id}", response_model=ScheduleView)
def get_schedule(schedule_id: str, tenant: TenantDependency) -> ScheduleView:
    return _out(_call(store.get_schedule, tenant.tenant_id, schedule_id))


@router.put(
    "/schedules/{schedule_id}",
    response_model=ScheduleView,
    dependencies=[require("workflows:write")],
)
def update_schedule(
    schedule_id: str, body: ScheduleUpdate, tenant: TenantDependency
) -> ScheduleView:
    current = _call(store.get_schedule, tenant.tenant_id, schedule_id)
    fields = body.model_dump(exclude_none=True)
    if "input" in fields:
        fields["input_json"] = fields.pop("input")
    cron = fields.get("cron", current["cron"])
    timezone = fields.get("timezone", current["timezone"])
    enabled = fields.get("enabled", current["enabled"])
    retimed = cron != current["cron"] or timezone != current["timezone"]
    # A cadence change or a re-enable starts counting from now: no catch-up burst.
    if not enabled:
        fields["next_fire_at"] = None
    elif retimed or not current["enabled"]:
        fields["next_fire_at"] = next_fire(cron, timezone, _now())
    return _out(_call(store.update_schedule, tenant.tenant_id, schedule_id, fields))


@router.delete(
    "/schedules/{schedule_id}",
    status_code=204,
    dependencies=[require("workflows:write")],
)
def delete_schedule(schedule_id: str, tenant: TenantDependency) -> None:
    _call(store.delete_schedule, tenant.tenant_id, schedule_id)


@router.post(
    "/schedules/{schedule_id}/trigger",
    response_model=TriggerResult,
    dependencies=[require("runs:execute")],
)
async def trigger_schedule(schedule_id: str, tenant: TenantDependency) -> TriggerResult:
    """Run the schedule's workflow now; its cadence is unchanged."""
    record = _call(store.get_schedule, tenant.tenant_id, schedule_id)
    event = run_event(record, tenant_id=tenant.tenant_id, trigger="manual")
    ids = await send_or_503(inngest_client, event)
    _call(store.record_fired, schedule_id, _now(), ids[0] if ids else None)
    return TriggerResult(schedule_id=schedule_id, event_ids=ids)
