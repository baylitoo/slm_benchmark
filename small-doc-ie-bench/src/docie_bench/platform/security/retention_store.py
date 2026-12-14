"""Per-tenant retention rules and GDPR erasure requests (SQL, studio pattern).

Tables are ensured lazily per engine under a PostgreSQL advisory lock, like
the anonymization vault, so no edit to ``init_engine`` is needed. Erasure
requests never hold a subject identifier: only keyed digests, the matched row
references and the matched field paths.
"""

from __future__ import annotations

import datetime as dt
import threading
import uuid
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Integer,
    String,
    Table,
    UniqueConstraint,
    select,
)
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.storage.db import Base, isoformat

_RETENTION_LOCK_KEY = 0x0D0C1E70


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class RetentionStoreUnavailableError(RuntimeError):
    """Raised when retention is used without a configured DATABASE_URL."""


class RetentionRule(Base):
    __tablename__ = "security_retention_rules"
    __table_args__ = (UniqueConstraint("tenant_id", "data_class", name="uq_retention_rule"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    data_class: Mapped[str] = mapped_column(String(64))
    # None = keep forever.
    keep_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    legal_hold: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_purged_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_purged_count: Mapped[int | None] = mapped_column(Integer, nullable=True)


class ErasureRequest(Base):
    __tablename__ = "security_erasure_requests"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(16), default="review")
    created_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # [{"kind": "email", "digest": "<hmac hex>"}] -- never the value itself.
    identifiers_json: Mapped[list[dict[str, str]]] = mapped_column(JSON, default=list)
    salt: Mapped[str] = mapped_column(String(64))
    # {class: {"action", "searchable", "count", "refs": [{"ref", "fields"}], "truncated"}}
    findings_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    certificate_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    executed_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    executed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)


_TABLES = (RetentionRule, ErasureRequest)
_ensured: set[str] = set()
_ensure_lock = threading.Lock()


def ensure_retention_tables(engine: Engine) -> None:
    """CREATE TABLE IF NOT EXISTS under an advisory lock on PostgreSQL."""
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _RETENTION_LOCK_KEY}
            )
        inspector = sa_inspect(connection)
        for model in _TABLES:
            table = model.__table__
            assert isinstance(table, Table)
            if not inspector.has_table(table.name):
                connection.execute(CreateTable(table, if_not_exists=True))
                for index in table.indexes:
                    connection.execute(CreateIndex(index, if_not_exists=True))


def ready(session: Session | None) -> Session:
    if session is None:
        raise RetentionStoreUnavailableError("Data retention requires a configured DATABASE_URL")
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    url = str(engine.url)
    if url not in _ensured:
        with _ensure_lock:
            if url not in _ensured:
                ensure_retention_tables(engine)
                _ensured.add(url)
    return session


def aware(value: dt.datetime | None) -> dt.datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=dt.UTC)


def rule_view(row: RetentionRule | None) -> dict[str, Any]:
    if row is None:
        return {
            "keep_days": None,
            "legal_hold": False,
            "updated_at": None,
            "updated_by": None,
            "last_purged_at": None,
            "last_purged_count": None,
        }
    return {
        "keep_days": row.keep_days,
        "legal_hold": bool(row.legal_hold),
        "updated_at": isoformat(aware(row.updated_at)),
        "updated_by": row.updated_by,
        "last_purged_at": isoformat(aware(row.last_purged_at)),
        "last_purged_count": row.last_purged_count,
    }


def rules_for(session: Session, tenant_id: str) -> dict[str, RetentionRule]:
    rows = session.scalars(select(RetentionRule).where(RetentionRule.tenant_id == tenant_id))
    return {row.data_class: row for row in rows}


def upsert_rule(
    session: Session,
    *,
    tenant_id: str,
    data_class: str,
    keep_days: int | None,
    legal_hold: bool,
    updated_by: str | None,
) -> RetentionRule:
    row = session.scalars(
        select(RetentionRule).where(
            RetentionRule.tenant_id == tenant_id, RetentionRule.data_class == data_class
        )
    ).first()
    if row is None:
        row = RetentionRule(tenant_id=tenant_id, data_class=data_class)
        session.add(row)
    row.keep_days = keep_days
    row.legal_hold = legal_hold
    row.updated_by = updated_by
    row.updated_at = utcnow()
    session.flush()
    return row


def scheduled_tenants(session: Session) -> list[str]:
    """Tenants with at least one finite, unheld rule -- the cron's work list."""
    statement = (
        select(RetentionRule.tenant_id)
        .where(RetentionRule.keep_days.is_not(None), RetentionRule.legal_hold.is_(False))
        .distinct()
    )
    return sorted(session.scalars(statement))


def new_erasure_id() -> str:
    return "er_" + uuid.uuid4().hex


def erasure_view(row: ErasureRequest, *, include_refs: bool = False) -> dict[str, Any]:
    findings: dict[str, Any] = {}
    for name, finding in (row.findings_json or {}).items():
        entry = {k: v for k, v in finding.items() if k != "refs"}
        if "fields" not in entry:
            refs = finding.get("refs", [])
            entry["fields"] = sorted({f for ref in refs for f in ref.get("fields", [])})[:50]
        if include_refs:
            entry["refs"] = finding.get("refs", [])
        findings[name] = entry
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        "status": row.status,
        "created_by": row.created_by,
        "identifiers": [
            {"kind": item.get("kind"), "digest": str(item.get("digest", ""))[:16]}
            for item in row.identifiers_json or []
        ],
        "findings": findings,
        "total_found": sum(int(f.get("count", 0)) for f in (row.findings_json or {}).values()),
        "created_at": isoformat(aware(row.created_at)),
        "executed_at": isoformat(aware(row.executed_at)),
        "executed_by": row.executed_by,
        "certificate": row.certificate_json,
    }


__all__ = [
    "ErasureRequest",
    "RetentionRule",
    "RetentionStoreUnavailableError",
    "aware",
    "ensure_retention_tables",
    "erasure_view",
    "new_erasure_id",
    "ready",
    "rule_view",
    "rules_for",
    "scheduled_tenants",
    "upsert_rule",
    "utcnow",
]
