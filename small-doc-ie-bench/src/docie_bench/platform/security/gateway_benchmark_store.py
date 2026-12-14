"""Gateway latency benchmark runs: one row per run, server-wide.

A run measures this server (its CPU, its encoder deployments), so it is not
tenant-scoped. Rows hold durations and counts only. Without a database the
runs live in process memory.
"""

from __future__ import annotations

import datetime as dt
import threading
import uuid
import weakref
from typing import Any

from sqlalchemy import JSON, DateTime, Index, String, Table, Text, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.models import isoformat, utcnow

RUNNING = "running"
FINAL = ("completed", "cancelled", "failed")
# A running row not touched for this long past its budget belongs to a dead process.
STALE_GRACE_SECONDS = 300

# Arbitrary-but-stable advisory-lock key ("docie gateway benchmark").
_LOCK_KEY = 0x0D0C1E6B1


class GatewayBenchmarkRun(Base):
    __tablename__ = "security_gateway_benchmarks"
    # At most one running row, enforced by the database: API processes sharing
    # it cannot both start a run.
    __table_args__ = (
        Index(
            "uq_gateway_benchmark_running",
            "status",
            unique=True,
            postgresql_where=sa_text("status = 'running'"),
            sqlite_where=sa_text("status = 'running'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    requested_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    cancel_requested: Mapped[str | None] = mapped_column(String(1), nullable=True)
    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    progress_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def ensure_benchmark_table(engine: Engine) -> bool:
    """Race-safe forward migration, same shape as ``ensure_upstream_table``."""
    from sqlalchemy.schema import CreateIndex, CreateTable

    table = GatewayBenchmarkRun.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _LOCK_KEY})
        existed = sa_inspect(connection).has_table(table.name)
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            connection.execute(CreateIndex(index, if_not_exists=True))
    return not existed


_ENSURED: weakref.WeakSet[Engine] = weakref.WeakSet()
_memory: dict[str, GatewayBenchmarkRun] = {}
_memory_lock = threading.Lock()


def reset_memory() -> None:
    with _memory_lock:
        _memory.clear()


def _ready(session: Session) -> Session:
    engine = session.get_bind()
    if isinstance(engine, Engine) and engine not in _ENSURED:
        ensure_benchmark_table(engine)
        _ENSURED.add(engine)
    return session


def _aware(value: dt.datetime | None) -> dt.datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=dt.UTC)
    return value


def _view(row: GatewayBenchmarkRun) -> dict[str, Any]:
    return {
        "id": row.id,
        "status": row.status,
        "cancel_requested": bool(row.cancel_requested),
        "params": dict(row.params_json or {}),
        "progress": dict(row.progress_json or {}),
        "result": row.result_json,
        "error": row.error,
        "started_at": isoformat(_aware(row.created_at)),
        "updated_at": isoformat(_aware(row.updated_at)),
        "finished_at": isoformat(_aware(row.finished_at)),
    }


def _is_stale(row: GatewayBenchmarkRun) -> bool:
    budget = float((row.params_json or {}).get("budget_seconds") or 0)
    touched = _aware(row.updated_at) or utcnow()
    return (utcnow() - touched).total_seconds() > budget + STALE_GRACE_SECONDS


def _expire(row: GatewayBenchmarkRun) -> None:
    row.status = "failed"
    row.error = "interrupted: the server process running this benchmark stopped"
    row.finished_at = row.updated_at = utcnow()


def _rows(session: Session | None) -> list[GatewayBenchmarkRun]:
    """Every run, newest first."""
    if session is None:
        return sorted(_memory.values(), key=lambda r: r.created_at, reverse=True)
    statement = select(GatewayBenchmarkRun).order_by(GatewayBenchmarkRun.created_at.desc())
    return list(_ready(session).scalars(statement.limit(50)))


def create_run(params: dict[str, Any], *, requested_by: str | None) -> dict[str, Any] | None:
    """Insert a running row; ``None`` when another run is still going.

    Two processes can both see no running row; the unique index on
    ``status = 'running'`` then lets exactly one insert through.
    """
    row = GatewayBenchmarkRun(
        id=str(uuid.uuid4()),
        status=RUNNING,
        requested_by=(requested_by or "")[:128] or None,
        params_json=params,
        progress_json={"done": 0, "total": 0},
        created_at=utcnow(),
        updated_at=utcnow(),
    )
    with _memory_lock:
        with session_scope() as session:
            for other in _rows(session):
                if other.status != RUNNING:
                    continue
                if not _is_stale(other):
                    return None
                _expire(other)
            if session is None:
                _memory[row.id] = row
                return _view(row)
        try:
            with session_scope() as session:
                assert session is not None
                _ready(session).add(row)
                session.flush()
                return _view(row)
        except IntegrityError:
            return None


def _get(session: Session | None, run_id: str) -> GatewayBenchmarkRun | None:
    if session is None:
        return _memory.get(run_id)
    return _ready(session).get(GatewayBenchmarkRun, run_id)


def get_run(run_id: str) -> dict[str, Any] | None:
    with _memory_lock, session_scope() as session:
        row = _get(session, run_id)
        return _view(row) if row is not None else None


def update_run(run_id: str, **fields: Any) -> None:
    """Set ``status`` / ``progress`` / ``result`` / ``error``; a final status stamps the end."""
    with _memory_lock, session_scope() as session:
        row = _get(session, run_id)
        if row is None:
            return
        if "progress" in fields:
            row.progress_json = fields["progress"]
        if "result" in fields:
            row.result_json = fields["result"]
        if "error" in fields:
            row.error = fields["error"]
        if "status" in fields:
            row.status = fields["status"]
            if row.status in FINAL:
                row.finished_at = utcnow()
        row.updated_at = utcnow()


def request_cancel(run_id: str) -> dict[str, Any] | None:
    with _memory_lock, session_scope() as session:
        row = _get(session, run_id)
        if row is None:
            return None
        if row.status == RUNNING:
            row.cancel_requested = "1"
        return _view(row)


def cancel_requested(run_id: str) -> bool:
    with _memory_lock, session_scope() as session:
        row = _get(session, run_id)
        return row is not None and bool(row.cancel_requested)


def overview() -> dict[str, Any]:
    """``current``: the run in progress; ``latest``: the last one with results;
    ``failed``: a failed run newer than ``latest``."""
    with _memory_lock, session_scope() as session:
        current: dict[str, Any] | None = None
        latest: dict[str, Any] | None = None
        failed: dict[str, Any] | None = None
        for row in _rows(session):
            if row.status == RUNNING and _is_stale(row):
                _expire(row)
            if row.status == RUNNING:
                current = current or _view(row)
            elif latest is None and row.result_json:
                latest = _view(row)
            elif latest is None and failed is None and row.status == "failed":
                failed = _view(row)
        return {"current": current, "latest": latest, "failed": failed}
