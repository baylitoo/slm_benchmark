"""Persistence for workflow cron schedules (``workflow_schedules``)."""

from __future__ import annotations

import datetime as dt
import threading
import uuid
import weakref
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, String, Table, Text, select, update
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.storage.db import Base, get_session_factory, isoformat, session_scope

# Arbitrary-but-stable advisory-lock key ("docie workflow schedules v1").
_SCHEDULE_LOCK_KEY = 0x0D0C1E2A


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def as_utc(value: dt.datetime | None) -> dt.datetime | None:
    """SQLite reads timestamps back naive; they were written as UTC."""
    if value is None:
        return None
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)


class WorkflowSchedule(Base):
    __tablename__ = "workflow_schedules"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(128))
    workflow: Mapped[str] = mapped_column(String(64), index=True)
    cron: Mapped[str] = mapped_column(String(128))
    timezone: Mapped[str] = mapped_column(String(64), default="UTC")
    input_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    next_fire_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    last_fired_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


def ensure_workflow_schedule_table(engine: Engine) -> bool:
    """Race-safe forward migration, same shape as ``ensure_evaluator_table``."""
    table = WorkflowSchedule.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _SCHEDULE_LOCK_KEY}
            )
        existed = sa_inspect(connection).has_table("workflow_schedules")
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            connection.execute(CreateIndex(index, if_not_exists=True))
    return not existed


_ensured: weakref.WeakSet[Engine] = weakref.WeakSet()
_ensure_lock = threading.Lock()


def _ensure_table() -> None:
    """Create the table on first use, until ``init_engine`` calls the migration itself."""
    factory = get_session_factory()
    engine = factory.kw.get("bind") if factory is not None else None
    if engine is None or engine in _ensured:
        return
    with _ensure_lock:
        if engine not in _ensured:
            ensure_workflow_schedule_table(engine)
            _ensured.add(engine)


class ScheduleStoreError(RuntimeError):
    pass


class ScheduleUnavailableError(ScheduleStoreError):
    pass


class ScheduleNotFoundError(ScheduleStoreError):
    pass


def view(row: WorkflowSchedule) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "workflow": row.workflow,
        "cron": row.cron,
        "timezone": row.timezone,
        "input": dict(row.input_json or {}),
        "enabled": row.enabled,
        "next_fire_at": isoformat(row.next_fire_at),
        "last_fired_at": isoformat(row.last_fired_at),
        "last_run_id": row.last_run_id,
        "last_error": row.last_error,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _session_or_raise(session: Session | None) -> Session:
    if session is None:
        raise ScheduleUnavailableError("Workflow schedules require DATABASE_URL")
    return session


def _get(session: Session, tenant_id: str, schedule_id: str) -> WorkflowSchedule:
    row = session.get(WorkflowSchedule, schedule_id)
    if row is None or row.tenant_id != tenant_id:
        raise ScheduleNotFoundError(f"schedule {schedule_id!r} not found")
    return row


def list_schedules(tenant_id: str) -> list[dict[str, Any]]:
    _ensure_table()
    with session_scope() as session:
        s = _session_or_raise(session)
        rows = s.scalars(
            select(WorkflowSchedule)
            .where(WorkflowSchedule.tenant_id == tenant_id)
            .order_by(WorkflowSchedule.created_at)
        )
        return [view(r) for r in rows]


def get_schedule(tenant_id: str, schedule_id: str) -> dict[str, Any]:
    _ensure_table()
    with session_scope() as session:
        return view(_get(_session_or_raise(session), tenant_id, schedule_id))


def create_schedule(tenant_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    _ensure_table()
    with session_scope() as session:
        s = _session_or_raise(session)
        row = WorkflowSchedule(id=uuid.uuid4().hex[:16], tenant_id=tenant_id, **fields)
        s.add(row)
        s.flush()
        return view(row)


def update_schedule(tenant_id: str, schedule_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    _ensure_table()
    with session_scope() as session:
        s = _session_or_raise(session)
        row = _get(s, tenant_id, schedule_id)
        for key, value in fields.items():
            setattr(row, key, value)
        s.flush()
        return view(row)


def delete_schedule(tenant_id: str, schedule_id: str) -> None:
    _ensure_table()
    with session_scope() as session:
        s = _session_or_raise(session)
        s.delete(_get(s, tenant_id, schedule_id))


def due_rows(now: dt.datetime) -> list[dict[str, Any]]:
    """Enabled schedules across all tenants whose ``next_fire_at`` has passed."""
    _ensure_table()
    with session_scope() as session:
        if session is None:
            return []
        rows = session.scalars(
            select(WorkflowSchedule)
            .where(WorkflowSchedule.enabled.is_(True))
            .where(WorkflowSchedule.next_fire_at.is_not(None))
            .where(WorkflowSchedule.next_fire_at <= now)
            .order_by(WorkflowSchedule.next_fire_at)
        )
        return [{**view(r), "tenant_id": r.tenant_id} for r in rows]


def claim_slot(schedule_id: str, slot: dt.datetime, next_fire_at: dt.datetime) -> bool:
    """Advance ``next_fire_at`` from ``slot`` only if no one else already did.

    A compare-and-set on the slot being fired: of two overlapping ticks,
    exactly one sees its UPDATE match a row, so a slot is fired once.
    """
    with session_scope() as session:
        s = _session_or_raise(session)
        result = s.execute(
            update(WorkflowSchedule)
            .where(WorkflowSchedule.id == schedule_id)
            .where(WorkflowSchedule.next_fire_at == slot)
            .values(next_fire_at=next_fire_at, updated_at=utcnow())
        )
        return bool(getattr(result, "rowcount", 0))


def slot_is_current(schedule_id: str, slot: dt.datetime) -> bool:
    with session_scope() as session:
        s = _session_or_raise(session)
        current = s.execute(
            select(WorkflowSchedule.id)
            .where(WorkflowSchedule.id == schedule_id)
            .where(WorkflowSchedule.next_fire_at == slot)
        ).first()
        return current is not None


def record_send_error(schedule_id: str, error: str) -> None:
    with session_scope() as session:
        s = _session_or_raise(session)
        s.execute(
            update(WorkflowSchedule)
            .where(WorkflowSchedule.id == schedule_id)
            .values(last_error=error, updated_at=utcnow())
        )


def record_fired(schedule_id: str, fired_at: dt.datetime, run_id: str | None) -> None:
    with session_scope() as session:
        s = _session_or_raise(session)
        s.execute(
            update(WorkflowSchedule)
            .where(WorkflowSchedule.id == schedule_id)
            .values(last_fired_at=fired_at, last_run_id=run_id, last_error=None)
        )
