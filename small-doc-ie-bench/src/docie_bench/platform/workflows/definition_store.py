"""Persistence for saved workflow definitions (``contracts.WorkflowSpec``)."""

from __future__ import annotations

import datetime as dt
import weakref
from typing import Any, cast

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Table, Text, delete, select
from sqlalchemy import text as sa_text
from sqlalchemy.engine import CursorResult, Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.storage.db import Base, isoformat, session_scope

# Arbitrary-but-stable advisory-lock key ("docie workflow defs v1").
_WORKFLOW_DEFS_LOCK_KEY = 0x0D0C1EF1
_ensured: weakref.WeakSet[Engine] = weakref.WeakSet()


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class WorkflowDefinitionRecord(Base):
    """A saved workflow: its spec plus a version bumped on every update."""

    __tablename__ = "workflow_definitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    spec_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


def ensure_workflow_definition_table(engine: Engine) -> None:
    """Race-safe CREATE TABLE IF NOT EXISTS, same shape as ``ensure_evaluator_table``."""
    table = WorkflowDefinitionRecord.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _WORKFLOW_DEFS_LOCK_KEY}
            )
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            connection.execute(CreateIndex(index, if_not_exists=True))
    _ensured.add(engine)


def _session(session: Session | None) -> Session:
    if session is None:
        raise WorkflowUnavailableError("Workflows require DATABASE_URL")
    engine = session.get_bind()
    if isinstance(engine, Engine) and engine not in _ensured:
        ensure_workflow_definition_table(engine)
    return session


class WorkflowStoreError(RuntimeError):
    pass


class WorkflowUnavailableError(WorkflowStoreError):
    pass


class WorkflowConflictError(WorkflowStoreError):
    pass


class WorkflowNotFoundError(WorkflowStoreError):
    pass


def _view(row: WorkflowDefinitionRecord) -> dict[str, Any]:
    return {
        **row.spec_json,
        "version": row.version,
        "enabled": row.enabled,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _write(row: WorkflowDefinitionRecord, spec: WorkflowSpec, enabled: bool) -> None:
    row.spec_json = spec.model_dump(mode="json")
    row.description = spec.description
    row.enabled = enabled


def _row(session: Session, name: str) -> WorkflowDefinitionRecord | None:
    return session.execute(
        select(WorkflowDefinitionRecord).where(WorkflowDefinitionRecord.name == name)
    ).scalar_one_or_none()


def create_workflow(spec: WorkflowSpec, *, enabled: bool = True) -> dict[str, Any]:
    with session_scope() as raw:
        session = _session(raw)
        row = WorkflowDefinitionRecord(name=spec.name, version=1)
        _write(row, spec, enabled)
        session.add(row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise WorkflowConflictError(f"workflow {spec.name!r} already exists") from exc
        return _view(row)


def update_workflow(name: str, spec: WorkflowSpec, *, enabled: bool = True) -> dict[str, Any]:
    if spec.name != name:
        raise WorkflowStoreError("a workflow cannot be renamed")
    with session_scope() as raw:
        session = _session(raw)
        row = _row(session, name)
        if row is None:
            raise WorkflowNotFoundError(f"workflow {name!r} does not exist")
        _write(row, spec, enabled)
        row.version = (row.version or 1) + 1
        session.flush()
        return _view(row)


def list_workflows() -> list[dict[str, Any]]:
    with session_scope() as raw:
        if raw is None:
            return []
        session = _session(raw)
        rows = session.execute(
            select(WorkflowDefinitionRecord).order_by(WorkflowDefinitionRecord.name)
        ).scalars()
        return [_view(row) for row in rows]


def get_workflow(name: str) -> dict[str, Any] | None:
    with session_scope() as raw:
        if raw is None:
            return None
        row = _row(_session(raw), name)
        return _view(row) if row is not None else None


def get_workflow_spec(name: str) -> WorkflowSpec | None:
    """The saved spec for ``name`` (enabled or not), or None. Used by the executor."""
    with session_scope() as raw:
        if raw is None:
            return None
        row = _row(_session(raw), name)
        return WorkflowSpec.model_validate(row.spec_json) if row is not None else None


def delete_workflow(name: str) -> None:
    with session_scope() as raw:
        session = _session(raw)
        result = cast(
            CursorResult[Any],
            session.execute(
                delete(WorkflowDefinitionRecord).where(WorkflowDefinitionRecord.name == name)
            ),
        )
        if result.rowcount == 0:
            raise WorkflowNotFoundError(f"workflow {name!r} does not exist")
