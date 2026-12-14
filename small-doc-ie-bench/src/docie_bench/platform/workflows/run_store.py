"""Durable workflow run history (``workflow_runs``), one row per ``RunRecord``.

The table is created on first use with the same race-safe
``CREATE TABLE IF NOT EXISTS`` (+ advisory lock on PostgreSQL) the studio
stores use, so ``init_engine`` needs no edit to know about it.
"""

from __future__ import annotations

import datetime as dt
import threading
import uuid
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, String, Table, select, update
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.platform.workflows.contracts import RunRecord, RunStatus
from docie_bench.platform.workflows.run_models import StepOutcome, WorkflowRun
from docie_bench.storage.db import Base, session_scope

_LOCK_KEY = 0x0D0C1E10
TERMINAL: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})


class RunStoreUnavailableError(RuntimeError):
    """No database configured: run history cannot be recorded."""


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class WorkflowRunRow(Base):
    __tablename__ = "workflow_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workflow: Mapped[str] = mapped_column(String(128), index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True, default="anonymous")
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued")
    trigger: Mapped[str] = mapped_column(String(32), default="manual")
    schedule_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    input_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    steps_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # NULL on rows written before the column existed: not a dry run.
    dry_run: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    finished_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class WorkflowFileOwnerRow(Base):
    """Which tenant stored a run input file: artifact-store keys are content
    addressed and carry no owner, so a run may read only keys its tenant owns."""

    __tablename__ = "workflow_file_owners"

    relkey: Mapped[str] = mapped_column(String(512), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


_ensured: set[int] = set()
_ensure_lock = threading.Lock()


def ensure_workflow_run_table(engine: Engine) -> None:
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _LOCK_KEY})
        for model in (WorkflowRunRow, WorkflowFileOwnerRow):
            table = model.__table__
            assert isinstance(table, Table)
            connection.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))
        # A table created before dry runs existed has no such column.
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS dry_run BOOLEAN")
            )
        elif "dry_run" not in {
            column["name"] for column in sa_inspect(connection).get_columns("workflow_runs")
        }:
            connection.execute(sa_text("ALTER TABLE workflow_runs ADD COLUMN dry_run BOOLEAN"))


def _ready(session: Session | None) -> Session:
    if session is None:
        raise RunStoreUnavailableError(
            "Workflow run history needs a database (set DATABASE_URL)."
        )
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    with _ensure_lock:
        if id(engine) not in _ensured:
            ensure_workflow_run_table(engine)
            _ensured.add(id(engine))
    return session


def _aware(value: dt.datetime | None) -> dt.datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=dt.UTC)
    return value


def _record(row: WorkflowRunRow) -> WorkflowRun:
    created = _aware(row.created_at)
    assert created is not None
    return WorkflowRun(
        id=row.id,
        workflow=row.workflow,
        status=row.status,  # type: ignore[arg-type]
        trigger=row.trigger,
        input=row.input_json or {},
        steps=[StepOutcome.model_validate(s) for s in row.steps_json or []],
        dry_run=bool(row.dry_run),
        created_at=created,
        finished_at=_aware(row.finished_at),
    )


def new_run_id() -> str:
    return f"wfr_{uuid.uuid4().hex}"


def create_run(
    *,
    workflow: str,
    inputs: dict[str, Any],
    trigger: str,
    tenant_id: str,
    schedule_id: str | None = None,
    run_id: str | None = None,
    dry_run: bool = False,
) -> WorkflowRun:
    with session_scope() as raw:
        session = _ready(raw)
        row = WorkflowRunRow(
            id=run_id or new_run_id(),
            workflow=workflow,
            tenant_id=tenant_id,
            status="queued",
            trigger=trigger,
            schedule_id=schedule_id,
            input_json=inputs,
            steps_json=[],
            dry_run=dry_run,
            created_at=utcnow(),
        )
        session.add(row)
        session.flush()
        return _record(row)


def get_run(run_id: str, *, tenant_id: str | None = None) -> WorkflowRun | None:
    """One run; ``tenant_id`` scopes the lookup (None = unscoped)."""
    with session_scope() as raw:
        session = _ready(raw)
        statement = select(WorkflowRunRow).where(WorkflowRunRow.id == run_id)
        if tenant_id is not None:
            statement = statement.where(WorkflowRunRow.tenant_id == tenant_id)
        row = session.execute(statement).scalar_one_or_none()
        return _record(row) if row is not None else None


def list_runs(
    *,
    tenant_id: str | None = None,
    workflow: str | None = None,
    status: str | None = None,
    limit: int = 100,
    include_dry_runs: bool = True,
) -> list[WorkflowRun]:
    """Newest first."""
    with session_scope() as raw:
        session = _ready(raw)
        statement = select(WorkflowRunRow)
        if tenant_id is not None:
            statement = statement.where(WorkflowRunRow.tenant_id == tenant_id)
        if workflow:
            statement = statement.where(WorkflowRunRow.workflow == workflow)
        if status:
            statement = statement.where(WorkflowRunRow.status == status)
        if not include_dry_runs:
            statement = statement.where(WorkflowRunRow.dry_run.is_not(True))
        rows = session.execute(
            statement.order_by(WorkflowRunRow.created_at.desc(), WorkflowRunRow.id.desc()).limit(
                limit
            )
        ).scalars()
        return [_record(row) for row in rows]


def save_progress(record: RunRecord) -> WorkflowRun:
    """Write the executor's view of a run, never overwriting a cancellation.

    One conditional UPDATE, so a concurrent ``cancel_run`` either lands first
    (and this matches no row) or after (and overrides this write).
    """
    with session_scope() as raw:
        session = _ready(raw)
        session.execute(
            update(WorkflowRunRow)
            .where(WorkflowRunRow.id == record.id, WorkflowRunRow.status != "cancelled")
            .values(
                status=record.status,
                steps_json=[s.model_dump(mode="json") for s in record.steps],
                finished_at=record.finished_at,
            )
            .execution_options(synchronize_session=False)
        )
        row = session.get(WorkflowRunRow, record.id, populate_existing=True)
        return _record(row) if row is not None else WorkflowRun.model_validate(record.model_dump())


def get_owner(run_id: str) -> str | None:
    """The tenant that started the run."""
    with session_scope() as raw:
        session = _ready(raw)
        return session.execute(
            select(WorkflowRunRow.tenant_id).where(WorkflowRunRow.id == run_id)
        ).scalar_one_or_none()


def get_status(run_id: str) -> RunStatus | None:
    with session_scope() as raw:
        session = _ready(raw)
        status = session.execute(
            select(WorkflowRunRow.status).where(WorkflowRunRow.id == run_id)
        ).scalar_one_or_none()
        return status  # type: ignore[return-value]


def cancel_run(run_id: str, *, tenant_id: str | None = None) -> WorkflowRun | None:
    """Mark a queued/running run cancelled; a finished run is returned as-is.

    A conditional UPDATE, so it cannot race a progress write into a lost cancel.
    """
    with session_scope() as raw:
        session = _ready(raw)
        scope = [WorkflowRunRow.id == run_id]
        if tenant_id is not None:
            scope.append(WorkflowRunRow.tenant_id == tenant_id)
        session.execute(
            update(WorkflowRunRow)
            .where(*scope, WorkflowRunRow.status.not_in(TERMINAL))
            .values(status="cancelled", finished_at=utcnow())
            .execution_options(synchronize_session=False)
        )
        row = session.execute(select(WorkflowRunRow).where(*scope)).scalar_one_or_none()
        if row is not None:
            session.refresh(row)
        return _record(row) if row is not None else None


def record_file_owner(relkey: str, tenant_id: str) -> None:
    """Grant ``tenant_id`` read access to a stored run input file (idempotent)."""
    with session_scope() as raw:
        session = _ready(raw)
        if session.get(WorkflowFileOwnerRow, (relkey, tenant_id)) is None:
            session.add(WorkflowFileOwnerRow(relkey=relkey, tenant_id=tenant_id))


def owns_file(relkey: str, tenant_id: str) -> bool:
    with session_scope() as raw:
        session = _ready(raw)
        return session.get(WorkflowFileOwnerRow, (relkey, tenant_id)) is not None
