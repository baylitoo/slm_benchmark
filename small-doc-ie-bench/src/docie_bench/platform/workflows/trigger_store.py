"""Persistence for workflow triggers and the objects their watchers have seen.

Secrets (a webhook's signing secret, a bucket's secret access key, a mailbox
password) are stored encrypted with ``studio.key_crypto`` and never appear in a
view. The seen table's unique ``(trigger_id, fingerprint)`` is what makes
polling idempotent; mailboxes instead keep a (UIDVALIDITY, last UID) cursor.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Integer,
    String,
    Text,
    UniqueConstraint,
    delete,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from docie_bench.storage.db import Base, isoformat, session_scope

TRIGGER_KINDS = ("webhook", "s3_watch", "folder_watch", "email_imap", "email_graph")
POLLED_KINDS = ("s3_watch", "folder_watch", "email_imap", "email_graph")
HOOK_PATH = "/v1/workflows/hooks/{id}"


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class WorkflowTrigger(Base):
    __tablename__ = "workflow_triggers"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(80))
    workflow: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    auth: Mapped[str] = mapped_column(String(16), default="hmac")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    input_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    secret_ciphertext: Mapped[str | None] = mapped_column(Text, nullable=True)
    credential_ciphertext: Mapped[str | None] = mapped_column(Text, nullable=True)
    baseline_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_polled_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_fired_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    fire_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class WorkflowTriggerSeen(Base):
    __tablename__ = "workflow_trigger_seen"
    __table_args__ = (UniqueConstraint("trigger_id", "fingerprint", name="uq_trigger_seen"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trigger_id: Mapped[str] = mapped_column(String(32), index=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class WorkflowTriggerCursor(Base):
    __tablename__ = "workflow_trigger_cursor"

    trigger_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # IMAP UIDVALIDITY and UIDs are unsigned 32-bit: they overflow a signed int4.
    uidvalidity: Mapped[int] = mapped_column(BigInteger)
    last_uid: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class WorkflowTriggerDelta(Base):
    """Where a Microsoft 365 mailbox trigger resumes: a Graph next/delta link."""

    __tablename__ = "workflow_trigger_delta"

    trigger_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    link: Mapped[str] = mapped_column(Text)
    # Received time of the newest message handled, to restart from if the link expires.
    watermark: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Messages received before this never start a run (None: existing mail is processed).
    floor: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class TriggerStoreUnavailableError(RuntimeError):
    pass


class TriggerNotFoundError(LookupError):
    pass


def _view(row: WorkflowTrigger) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "name": row.name,
        "workflow": row.workflow,
        "kind": row.kind,
        "auth": row.auth,
        "enabled": row.enabled,
        "config": dict(row.config_json or {}),
        "input": dict(row.input_json or {}),
        "has_secret": bool(row.secret_ciphertext),
        "has_credential": bool(row.credential_ciphertext),
        "hook_path": HOOK_PATH.format(id=row.id) if row.kind == "webhook" else None,
        "baseline_at": isoformat(row.baseline_at),
        "last_polled_at": isoformat(row.last_polled_at),
        "last_fired_at": isoformat(row.last_fired_at),
        "last_error": row.last_error,
        "fire_count": row.fire_count or 0,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _scoped(row: WorkflowTrigger | None, tenant_id: str | None) -> WorkflowTrigger:
    if row is None or (tenant_id is not None and row.tenant_id != tenant_id):
        raise TriggerNotFoundError("trigger not found")
    return row


def new_trigger_id() -> str:
    return f"trg_{uuid.uuid4().hex[:20]}"


def create_trigger(
    *,
    tenant_id: str,
    name: str,
    workflow: str,
    kind: str,
    auth: str,
    enabled: bool,
    config: dict[str, Any],
    input: dict[str, Any],  # noqa: A002 - mirrors RunRequest.input
    secret_ciphertext: str | None,
    credential_ciphertext: str | None,
) -> dict[str, Any]:
    with session_scope() as session:
        if session is None:
            raise TriggerStoreUnavailableError("Workflow triggers require DATABASE_URL")
        row = WorkflowTrigger(
            id=new_trigger_id(),
            tenant_id=tenant_id,
            name=name,
            workflow=workflow,
            kind=kind,
            auth=auth,
            enabled=enabled,
            config_json=config,
            input_json=input,
            secret_ciphertext=secret_ciphertext,
            credential_ciphertext=credential_ciphertext,
            fire_count=0,
        )
        session.add(row)
        session.flush()
        return _view(row)


def list_triggers(tenant_id: str | None) -> list[dict[str, Any]]:
    with session_scope() as session:
        if session is None:
            return []
        statement = select(WorkflowTrigger).order_by(WorkflowTrigger.created_at.desc())
        if tenant_id is not None:
            statement = statement.where(WorkflowTrigger.tenant_id == tenant_id)
        return [_view(row) for row in session.execute(statement).scalars()]


def get_trigger(trigger_id: str, tenant_id: str | None = None) -> dict[str, Any]:
    with session_scope() as session:
        if session is None:
            raise TriggerStoreUnavailableError("Workflow triggers require DATABASE_URL")
        return _view(_scoped(session.get(WorkflowTrigger, trigger_id), tenant_id))


def get_secrets(trigger_id: str) -> tuple[str | None, str | None]:
    """(signing secret ciphertext, credential ciphertext). Internal use only."""
    with session_scope() as session:
        if session is None:
            raise TriggerStoreUnavailableError("Workflow triggers require DATABASE_URL")
        row = _scoped(session.get(WorkflowTrigger, trigger_id), None)
        return row.secret_ciphertext, row.credential_ciphertext


def update_trigger(
    trigger_id: str, tenant_id: str | None, changes: dict[str, Any]
) -> dict[str, Any]:
    """Apply column changes (``config``/``input`` map to their JSON columns)."""
    columns = {"config": "config_json", "input": "input_json"}
    with session_scope() as session:
        if session is None:
            raise TriggerStoreUnavailableError("Workflow triggers require DATABASE_URL")
        row = _scoped(session.get(WorkflowTrigger, trigger_id), tenant_id)
        for key, value in changes.items():
            setattr(row, columns.get(key, key), value)
        session.flush()
        return _view(row)


def delete_trigger(trigger_id: str, tenant_id: str | None) -> None:
    with session_scope() as session:
        if session is None:
            raise TriggerStoreUnavailableError("Workflow triggers require DATABASE_URL")
        row = _scoped(session.get(WorkflowTrigger, trigger_id), tenant_id)
        session.execute(
            delete(WorkflowTriggerSeen).where(WorkflowTriggerSeen.trigger_id == trigger_id)
        )
        session.execute(
            delete(WorkflowTriggerCursor).where(WorkflowTriggerCursor.trigger_id == trigger_id)
        )
        session.execute(
            delete(WorkflowTriggerDelta).where(WorkflowTriggerDelta.trigger_id == trigger_id)
        )
        session.delete(row)


def enabled_watchers() -> list[dict[str, Any]]:
    with session_scope() as session:
        if session is None:
            return []
        statement = select(WorkflowTrigger).where(
            WorkflowTrigger.enabled.is_(True),
            WorkflowTrigger.kind.in_(POLLED_KINDS),
        )
        return [_view(row) for row in session.execute(statement).scalars()]


def unseen(trigger_id: str, fingerprints: list[str]) -> set[str]:
    if not fingerprints:
        return set()
    with session_scope() as session:
        if session is None:
            return set()
        known: set[str] = set()
        for start in range(0, len(fingerprints), 500):
            chunk = fingerprints[start : start + 500]
            known.update(
                session.execute(
                    select(WorkflowTriggerSeen.fingerprint).where(
                        WorkflowTriggerSeen.trigger_id == trigger_id,
                        WorkflowTriggerSeen.fingerprint.in_(chunk),
                    )
                ).scalars()
            )
        return set(fingerprints) - known


def mark_seen(trigger_id: str, fingerprints: list[str]) -> int:
    """Record fingerprints; already-known ones are skipped. Returns rows added."""
    added = 0
    for fingerprint in unseen(trigger_id, fingerprints):
        try:
            with session_scope() as session:
                if session is None:
                    return added
                session.add(WorkflowTriggerSeen(trigger_id=trigger_id, fingerprint=fingerprint))
            added += 1
        except IntegrityError:
            continue
    return added


def forget_seen(trigger_id: str) -> None:
    with session_scope() as session:
        if session is None:
            return
        session.execute(
            delete(WorkflowTriggerSeen).where(WorkflowTriggerSeen.trigger_id == trigger_id)
        )
        session.execute(
            delete(WorkflowTriggerCursor).where(WorkflowTriggerCursor.trigger_id == trigger_id)
        )
        session.execute(
            delete(WorkflowTriggerDelta).where(WorkflowTriggerDelta.trigger_id == trigger_id)
        )


def get_cursor(trigger_id: str) -> tuple[int, int] | None:
    """(uidvalidity, last_uid) of a mailbox trigger, or None before its first poll."""
    with session_scope() as session:
        if session is None:
            return None
        row = session.get(WorkflowTriggerCursor, trigger_id)
        return (row.uidvalidity, row.last_uid) if row else None


def set_cursor(trigger_id: str, uidvalidity: int, last_uid: int) -> None:
    with session_scope() as session:
        if session is None:
            return
        row = session.get(WorkflowTriggerCursor, trigger_id)
        if row is None:
            session.add(
                WorkflowTriggerCursor(
                    trigger_id=trigger_id, uidvalidity=uidvalidity, last_uid=last_uid
                )
            )
        else:
            row.uidvalidity = uidvalidity
            row.last_uid = last_uid


def _utc(value: dt.datetime | None) -> dt.datetime | None:
    # SQLite returns a stored UTC time without its zone.
    return value.replace(tzinfo=dt.UTC) if value and not value.tzinfo else value


def get_delta(trigger_id: str) -> tuple[str, dt.datetime | None, dt.datetime | None] | None:
    """(link, watermark, floor) of a Microsoft 365 mailbox trigger, None before its first poll."""
    with session_scope() as session:
        if session is None:
            return None
        row = session.get(WorkflowTriggerDelta, trigger_id)
        if row is None:
            return None
        return row.link, _utc(row.watermark), _utc(row.floor)


def set_delta(
    trigger_id: str,
    link: str,
    watermark: dt.datetime | None,
    *,
    floor: dt.datetime | None = None,
) -> None:
    """Store the link; ``floor`` is written only with the first link."""
    with session_scope() as session:
        if session is None:
            return
        row = session.get(WorkflowTriggerDelta, trigger_id)
        if row is None:
            session.add(
                WorkflowTriggerDelta(
                    trigger_id=trigger_id, link=link, watermark=watermark, floor=floor
                )
            )
        else:
            row.link = link
            if watermark is not None:
                row.watermark = watermark


def prune_seen(trigger_id: str, keep: set[str]) -> int:
    """Forget objects no longer listed, so the table tracks the source's size."""
    with session_scope() as session:
        if session is None:
            return 0
        stored = set(
            session.execute(
                select(WorkflowTriggerSeen.fingerprint).where(
                    WorkflowTriggerSeen.trigger_id == trigger_id
                )
            ).scalars()
        )
        gone = list(stored - keep)
        for start in range(0, len(gone), 500):
            session.execute(
                delete(WorkflowTriggerSeen).where(
                    WorkflowTriggerSeen.trigger_id == trigger_id,
                    WorkflowTriggerSeen.fingerprint.in_(gone[start : start + 500]),
                )
            )
        return len(gone)


def record_poll(
    trigger_id: str, *, at: dt.datetime, error: str | None, baseline: bool = False
) -> None:
    with session_scope() as session:
        if session is None:
            return
        row = session.get(WorkflowTrigger, trigger_id)
        if row is None:
            return
        row.last_polled_at = at
        row.last_error = error
        if baseline and row.baseline_at is None:
            row.baseline_at = at


def record_fire(trigger_id: str, *, at: dt.datetime, count: int = 1) -> None:
    with session_scope() as session:
        if session is None:
            return
        row = session.get(WorkflowTrigger, trigger_id)
        if row is None:
            return
        row.last_fired_at = at
        row.fire_count = (row.fire_count or 0) + count
