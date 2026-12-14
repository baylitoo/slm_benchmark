"""Durable batch jobs for /v1/documents/batches: one job row, one row per file.

Tables are created on first use (race-safe ``CREATE TABLE IF NOT EXISTS``,
advisory lock on PostgreSQL), so ``init_engine`` needs no edit. Job counts are
derived from the item rows at read time, never kept as counters, so parallel
items cannot lose an update.
"""

from __future__ import annotations

import datetime as dt
import threading
import uuid
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
    select,
    update,
)
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.storage.db import Base, isoformat, session_scope

_LOCK_KEY = 0x0D0C1E37

JOB_TERMINAL = frozenset({"completed", "failed", "cancelled"})
ITEM_TERMINAL = frozenset({"done", "failed", "cancelled"})
ITEM_STATUSES = ("pending", "running", "done", "failed", "cancelled")


class BatchJobStoreUnavailableError(RuntimeError):
    """No database configured: batch jobs cannot be recorded."""


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class DocumentBatchJob(Base):
    __tablename__ = "document_batch_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(200))
    operation: Mapped[str] = mapped_column(String(32))
    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String(1000), default="upload")
    # Who to call the operations as -- a reference resolved at run time
    # (see batch_runner.resolve_credential), never a secret.
    credential_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), index=True, default="queued")
    mode: Mapped[str] = mapped_column(String(16), default="inline")
    error_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DocumentBatchItem(Base):
    __tablename__ = "document_batch_items"
    __table_args__ = (UniqueConstraint("job_id", "position", name="uq_document_batch_item"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("document_batch_jobs.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    filename: Mapped[str] = mapped_column(String(300))
    input_relkey: Mapped[str | None] = mapped_column(String(500), nullable=True)
    source_key: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_relkey: Mapped[str | None] = mapped_column(String(500), nullable=True)
    output_relkey: Mapped[str | None] = mapped_column(String(500), nullable=True)
    output_name: Mapped[str | None] = mapped_column(String(300), nullable=True)
    summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


_ensured: set[int] = set()
_ensure_lock = threading.Lock()


def ensure_batch_job_tables(engine: Engine) -> None:
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _LOCK_KEY})
        for model in (DocumentBatchJob, DocumentBatchItem):
            table = model.__table__
            assert isinstance(table, Table)
            connection.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))


def _ready(session: Session | None) -> Session:
    if session is None:
        raise BatchJobStoreUnavailableError(
            "Batch jobs need a database to track every file (set DATABASE_URL)."
        )
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    with _ensure_lock:
        if id(engine) not in _ensured:
            ensure_batch_job_tables(engine)
            _ensured.add(id(engine))
    return session


def _counts(session: Session, job_ids: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {jid: dict.fromkeys(ITEM_STATUSES, 0) for jid in job_ids}
    if not job_ids:
        return out
    rows = session.execute(
        select(DocumentBatchItem.job_id, DocumentBatchItem.status, func.count())
        .where(DocumentBatchItem.job_id.in_(job_ids))
        .group_by(DocumentBatchItem.job_id, DocumentBatchItem.status)
    ).all()
    for job_id, status, count in rows:
        out[job_id][status] = int(count)
    return out


def _job_view(job: DocumentBatchJob, counts: dict[str, int]) -> dict[str, Any]:
    total = sum(counts.values())
    finished = counts["done"] + counts["failed"] + counts["cancelled"]
    return {
        "id": job.id,
        "tenant_id": job.tenant_id,
        "name": job.name,
        "operation": job.operation,
        "params": job.params_json or {},
        "source": job.source,
        "status": job.status,
        "mode": job.mode,
        "error": job.error_text,
        "counts": {"total": total, **counts},
        "progress": round(finished / total, 4) if total else 0.0,
        "created_at": isoformat(job.created_at),
        "started_at": isoformat(job.started_at),
        "finished_at": isoformat(job.finished_at),
    }


def _item_view(item: DocumentBatchItem) -> dict[str, Any]:
    return {
        "position": item.position,
        "filename": item.filename,
        "size_bytes": item.size_bytes,
        "status": item.status,
        "attempts": item.attempts,
        "error": item.error_text,
        "result_ref": item.result_relkey,
        "output_ref": item.output_relkey,
        "output_name": item.output_name,
        "summary": item.summary_json,
        "latency_ms": item.latency_ms,
        "updated_at": isoformat(item.updated_at),
    }


def new_job_id() -> str:
    return f"dbj_{uuid.uuid4().hex}"


def create_job(
    *,
    tenant_id: str,
    name: str,
    operation: str,
    params: dict[str, Any],
    source: str,
    credential: dict[str, Any],
    mode: str,
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    """``files``: ``{filename, input_relkey | source_key, size_bytes}`` in order."""
    with session_scope() as raw:
        session = _ready(raw)
        job = DocumentBatchJob(
            id=new_job_id(),
            tenant_id=tenant_id,
            name=name,
            operation=operation,
            params_json=params,
            source=source,
            credential_json=credential,
            status="queued",
            mode=mode,
        )
        session.add(job)
        session.flush()
        session.add_all(
            DocumentBatchItem(
                job_id=job.id,
                position=i,
                filename=str(f["filename"])[:300],
                input_relkey=f.get("input_relkey"),
                source_key=f.get("source_key"),
                size_bytes=f.get("size_bytes"),
                status="pending",
                attempts=0,
            )
            for i, f in enumerate(files)
        )
        session.flush()
        return _job_view(job, _counts(session, [job.id])[job.id])


def _owned(session: Session, job_id: str, tenant_id: str | None) -> DocumentBatchJob | None:
    job = session.get(DocumentBatchJob, job_id)
    if job is None or (tenant_id is not None and job.tenant_id != tenant_id):
        return None
    return job


def list_jobs(
    *, tenant_id: str | None, limit: int = 50, offset: int = 0
) -> tuple[list[dict[str, Any]], int]:
    """Newest first; ``tenant_id=None`` lists every tenant (operator)."""
    with session_scope() as raw:
        session = _ready(raw)
        query = select(DocumentBatchJob)
        count_query = select(func.count()).select_from(DocumentBatchJob)
        if tenant_id is not None:
            query = query.where(DocumentBatchJob.tenant_id == tenant_id)
            count_query = count_query.where(DocumentBatchJob.tenant_id == tenant_id)
        total = int(session.scalar(count_query) or 0)
        jobs = session.scalars(
            query.order_by(DocumentBatchJob.created_at.desc()).offset(offset).limit(limit)
        ).all()
        counts = _counts(session, [j.id for j in jobs])
        return [_job_view(j, counts[j.id]) for j in jobs], total


def get_job(job_id: str, *, tenant_id: str | None = None) -> dict[str, Any] | None:
    with session_scope() as raw:
        session = _ready(raw)
        job = _owned(session, job_id, tenant_id)
        if job is None:
            return None
        return _job_view(job, _counts(session, [job.id])[job.id])


def job_credential(job_id: str) -> dict[str, Any]:
    with session_scope() as raw:
        session = _ready(raw)
        job = session.get(DocumentBatchJob, job_id)
        return dict(job.credential_json or {}) if job is not None else {}


def list_items(
    job_id: str, *, status: str | None = None, offset: int = 0, limit: int | None = None
) -> tuple[list[dict[str, Any]], int]:
    with session_scope() as raw:
        session = _ready(raw)
        query = select(DocumentBatchItem).where(DocumentBatchItem.job_id == job_id)
        count_query = (
            select(func.count())
            .select_from(DocumentBatchItem)
            .where(DocumentBatchItem.job_id == job_id)
        )
        if status:
            query = query.where(DocumentBatchItem.status == status)
            count_query = count_query.where(DocumentBatchItem.status == status)
        query = query.order_by(DocumentBatchItem.position).offset(offset)
        if limit is not None:
            query = query.limit(limit)
        total = int(session.scalar(count_query) or 0)
        return [_item_view(i) for i in session.scalars(query).all()], total


def pending_positions(job_id: str) -> list[int]:
    with session_scope() as raw:
        session = _ready(raw)
        return list(
            session.scalars(
                select(DocumentBatchItem.position)
                .where(
                    DocumentBatchItem.job_id == job_id,
                    DocumentBatchItem.status.in_(("pending", "running")),
                )
                .order_by(DocumentBatchItem.position)
            ).all()
        )


def mark_job_running(job_id: str) -> None:
    with session_scope() as raw:
        session = _ready(raw)
        session.execute(
            update(DocumentBatchJob)
            .where(DocumentBatchJob.id == job_id, DocumentBatchJob.status == "queued")
            .values(status="running", started_at=utcnow())
        )


def start_item(job_id: str, position: int) -> dict[str, Any] | None:
    """Take one file for work: ``pending``/``running`` -> ``running``, attempts+1.

    ``running`` is re-takable so a crashed worker's item resumes. Returns None
    when the item is already settled or the job was cancelled.
    """
    with session_scope() as raw:
        session = _ready(raw)
        job = session.get(DocumentBatchJob, job_id)
        if job is None or job.status == "cancelled":
            return None
        result = session.execute(
            update(DocumentBatchItem)
            .where(
                DocumentBatchItem.job_id == job_id,
                DocumentBatchItem.position == position,
                DocumentBatchItem.status.in_(("pending", "running")),
            )
            .values(status="running", attempts=DocumentBatchItem.attempts + 1, updated_at=utcnow())
        )
        if getattr(result, "rowcount", 0) != 1:
            return None
        item = session.scalars(
            select(DocumentBatchItem).where(
                DocumentBatchItem.job_id == job_id, DocumentBatchItem.position == position
            )
        ).one()
        return {
            **_item_view(item),
            "input_relkey": item.input_relkey,
            "source_key": item.source_key,
            "operation": job.operation,
            "params": dict(job.params_json or {}),
            "source": job.source,
        }


def finish_item(
    job_id: str,
    position: int,
    *,
    status: str,
    error: str | None = None,
    result_relkey: str | None = None,
    output_relkey: str | None = None,
    output_name: str | None = None,
    summary: dict[str, Any] | None = None,
    latency_ms: int | None = None,
) -> None:
    """Record a file's outcome; ``pending`` puts it back for another attempt."""
    with session_scope() as raw:
        session = _ready(raw)
        session.execute(
            update(DocumentBatchItem)
            .where(
                DocumentBatchItem.job_id == job_id,
                DocumentBatchItem.position == position,
                DocumentBatchItem.status == "running",
            )
            .values(
                status=status,
                error_text=error[:4000] if error else None,
                result_relkey=result_relkey,
                output_relkey=output_relkey,
                output_name=output_name,
                summary_json=summary,
                latency_ms=latency_ms,
                updated_at=utcnow(),
            )
        )


def settle_job(job_id: str) -> dict[str, Any] | None:
    """Mark the job finished once no file is left to run."""
    with session_scope() as raw:
        session = _ready(raw)
        job = session.get(DocumentBatchJob, job_id)
        if job is None:
            return None
        counts = _counts(session, [job_id])[job_id]
        if job.status not in JOB_TERMINAL and counts["pending"] == 0 and counts["running"] == 0:
            job.status = "completed"
            job.finished_at = utcnow()
            session.flush()
        return _job_view(job, counts)


def fail_job(job_id: str, error: str) -> None:
    with session_scope() as raw:
        session = _ready(raw)
        job = session.get(DocumentBatchJob, job_id)
        if job is not None and job.status not in JOB_TERMINAL:
            job.status = "failed"
            job.error_text = error[:4000]
            job.finished_at = utcnow()


def cancel_job(job_id: str, *, tenant_id: str | None) -> dict[str, Any] | None:
    """Stop a job: files not yet started are cancelled; running ones finish."""
    with session_scope() as raw:
        session = _ready(raw)
        job = _owned(session, job_id, tenant_id)
        if job is None:
            return None
        if job.status not in JOB_TERMINAL:
            job.status = "cancelled"
            job.finished_at = utcnow()
            session.execute(
                update(DocumentBatchItem)
                .where(DocumentBatchItem.job_id == job_id, DocumentBatchItem.status == "pending")
                .values(status="cancelled", updated_at=utcnow())
            )
            session.flush()
        return _job_view(job, _counts(session, [job_id])[job_id])


def reset_failed(job_id: str, *, tenant_id: str | None) -> tuple[dict[str, Any] | None, int]:
    """Put failed (and cancelled) files back to ``pending`` and reopen the job."""
    with session_scope() as raw:
        session = _ready(raw)
        job = _owned(session, job_id, tenant_id)
        if job is None:
            return None, 0
        result = session.execute(
            update(DocumentBatchItem)
            .where(
                DocumentBatchItem.job_id == job_id,
                DocumentBatchItem.status.in_(("failed", "cancelled")),
            )
            .values(status="pending", error_text=None, updated_at=utcnow())
        )
        reset = int(getattr(result, "rowcount", 0) or 0)
        if reset:
            job.status = "queued"
            job.error_text = None
            job.finished_at = None
        session.flush()
        return _job_view(job, _counts(session, [job_id])[job_id]), reset


__all__ = [
    "BatchJobStoreUnavailableError",
    "DocumentBatchItem",
    "DocumentBatchJob",
    "cancel_job",
    "create_job",
    "fail_job",
    "finish_item",
    "get_job",
    "job_credential",
    "list_items",
    "list_jobs",
    "mark_job_running",
    "pending_positions",
    "reset_failed",
    "settle_job",
    "start_item",
]
