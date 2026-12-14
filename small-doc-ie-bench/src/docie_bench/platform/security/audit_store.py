"""Security audit log: one row per AI Security decision, never the data itself.

A row records WHO (tenant + Studio-issued key id, same attribution as
``usage_records``), WHAT (action, verdict, entity-type counts) and HOW
(latency, input length, request id, node). It never holds the text that was
inspected, a detected value or a placeholder mapping: ``record_event`` accepts
a fixed set of fields, drops anything else, and only keeps entity-type keys
made of letters and underscores (``EMAIL``, ``CREDIT_CARD``; case-folded to
upper). Emails, numbers, IBANs and multi-word names are rejected; a single
alphabetic word cannot be told apart from a label, so callers pass their
detector's type labels, never span text.

Recording from a security route is one line through the ``AuditDependency``
FastAPI dependency, which binds tenant, key and request id::

    from docie_bench.platform.security.audit_store import AuditDependency

    @router.post("/pii/detect")
    def detect(body: DetectRequest, audit: AuditDependency) -> DetectResponse:
        ...
        audit("pii.detect", verdict="flagged", entity_counts={"EMAIL": 2},
              latency_ms=elapsed_ms, input_chars=len(body.text))

Actions are listed in ``ACTIONS`` (any lowercase slug is accepted). Verdicts:
``allowed``, ``flagged``, ``masked``, ``blocked``, ``error``; the short forms
other modules use (``allow``, ``flag``, ``block``) are stored as these. The
Audit page counts ``blocked`` as a block and sums entity counts of ``masked``
events (plus every ``anonymize`` event and flagged gateway calls, which mask
too) as entities masked. ``retention.*``
events count purged or erased rows per data class, ``guardrails.check`` the
checks that fired, ``verify`` claims, ``deanonymize`` restored tokens and
``policies.simulate`` a sample text: those counts stay out of the entity totals.

``overhead_ms`` is what the privacy gateway added to a call, separately from
``latency_ms`` (the whole round trip).

Recording is best-effort like ``usage_store.record_usage``: no DATABASE_URL or
a failing database logs a warning and returns ``False``; it never raises into
the request being audited.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import time
import uuid
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Request
from sqlalchemy import JSON, DateTime, Integer, String, Table, func, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from docie_bench.security import TenantDependency
from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.models import isoformat, utcnow

logger = logging.getLogger("docie_bench.platform.security.audit_store")

# Advisory-lock key for this table's migration; deliberately outside the
# 0x0D0C1E.. sequence the studio stores use.
_AUDIT_LOCK_KEY = 0x0D0CA0D1

ACTIONS = (
    "pii.detect",
    "anonymize",
    "deanonymize",
    "guardrails.check",
    "redact.pdf",
    "redact.pdf.apply",
    "verify",
    "verify.extraction",
    "gateway.chat",
    "policies.simulate",
    "retention.purge",
    "retention.erasure",
)
VERDICTS = ("allowed", "flagged", "masked", "blocked", "error")
VERDICT_ALIASES = {"allow": "allowed", "flag": "flagged", "mask": "masked", "block": "blocked"}
# Counts of these actions are rows, checks, claims or a simulation's sample
# text, not entities detected in traffic.
_NON_ENTITY_ACTIONS = ("retention.", "guardrails.", "verify", "deanonymize", "policies.")
WINDOW_HOURS = {"1h": 1, "24h": 24, "7d": 7 * 24, "30d": 30 * 24}
MAX_ENTITY_TYPES = 32

_SLUG = re.compile(r"^[a-z][a-z0-9_.-]{0,47}$")
_ENTITY_TYPE = re.compile(r"^[A-Z][A-Z_]{0,31}$")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class SecurityAuditEvent(Base):
    """One security decision. Counts and labels only, never inspected content."""

    __tablename__ = "security_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    tenant_id: Mapped[str] = mapped_column(String(128), index=True, default="anonymous")
    api_key_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    action: Mapped[str] = mapped_column(String(48), index=True)
    verdict: Mapped[str] = mapped_column(String(48), index=True)
    entity_counts_json: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_chars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overhead_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)


def ensure_security_audit_table(engine: Engine) -> bool:
    """Race-safe ``CREATE TABLE IF NOT EXISTS`` plus the columns added since."""
    from sqlalchemy.schema import CreateIndex, CreateTable

    table = SecurityAuditEvent.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _AUDIT_LOCK_KEY}
            )
        existed = sa_inspect(connection).has_table(SecurityAuditEvent.__tablename__)
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            connection.execute(CreateIndex(index, if_not_exists=True))
        # A table created before the gateway reported its overhead has no such column.
        name = SecurityAuditEvent.__tablename__
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text(f"ALTER TABLE {name} ADD COLUMN IF NOT EXISTS overhead_ms INTEGER")
            )
        elif "overhead_ms" not in {c["name"] for c in sa_inspect(connection).get_columns(name)}:
            connection.execute(sa_text(f"ALTER TABLE {name} ADD COLUMN overhead_ms INTEGER"))
    return not existed


_ensured: weakref.WeakSet[Engine] = weakref.WeakSet()


def _ensure_for(session: Session) -> None:
    # Processes that never imported this module before init_engine's
    # create_all (the worker) get the table on first use.
    engine = session.get_bind()
    if isinstance(engine, Engine) and engine not in _ensured:
        ensure_security_audit_table(engine)
        _ensured.add(engine)


def _slug(value: Any, fallback: str) -> str:
    text = str(value).strip().lower() if value is not None else ""
    return text if _SLUG.match(text) else fallback


def normalize_verdict(value: Any) -> str:
    """A verdict in the audit vocabulary (``allow`` -> ``allowed``, ...)."""
    slug = _slug(value, "unknown")
    return VERDICT_ALIASES.get(slug, slug)


def _entity_counts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    counts: dict[str, int] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int):
            continue
        label = key.upper()
        if not _ENTITY_TYPE.match(label) or value < 0:
            continue
        counts[label] = counts.get(label, 0) + value
        if len(counts) >= MAX_ENTITY_TYPES:
            break
    return counts


def _non_negative(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return max(0, int(value))


def _short_id(value: Any, pattern: re.Pattern[str] = _REQUEST_ID) -> str | None:
    return value if isinstance(value, str) and pattern.match(value) else None


def record_event(
    *,
    action: str,
    verdict: str,
    tenant_id: str | None = None,
    api_key_id: str | None = None,
    entity_counts: dict[str, int] | None = None,
    latency_ms: int | float | None = None,
    input_chars: int | None = None,
    overhead_ms: int | float | None = None,
    request_id: str | None = None,
    node_id: str | None = None,
    **unknown: Any,
) -> bool:
    """Insert one audit row. Never raises; returns whether a row was written."""
    try:
        if unknown:
            logger.warning("security audit: dropped unsupported fields %s", sorted(unknown))
        row = SecurityAuditEvent(
            created_at=utcnow(),
            tenant_id=(tenant_id or "anonymous")[:128],
            api_key_id=_short_id(api_key_id),
            action=_slug(action, "unknown"),
            verdict=normalize_verdict(verdict),
            entity_counts_json=_entity_counts(entity_counts),
            latency_ms=_non_negative(latency_ms),
            input_chars=_non_negative(input_chars),
            overhead_ms=_non_negative(overhead_ms),
            request_id=_short_id(request_id),
            node_id=_short_id(node_id, re.compile(r"^[A-Za-z0-9._:-]{1,128}$")),
        )
        with session_scope() as session:
            if session is None:
                return False
            _ensure_for(session)
            session.add(row)
        return True
    except Exception as exc:  # noqa: BLE001 - the audited request must never fail on it
        # Exception type only: its message could carry a field value.
        logger.warning("security audit unavailable (%s): event not recorded", type(exc).__name__)
        return False


@dataclass(frozen=True)
class AuditFilters:
    action: str | None = None
    verdict: str | None = None
    since: dt.datetime | None = None
    until: dt.datetime | None = None
    api_key_id: str | None = None


def _utc(value: dt.datetime | None) -> dt.datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)


def _filtered(statement: Any, tenant_id: str, filters: AuditFilters) -> Any:
    statement = statement.where(SecurityAuditEvent.tenant_id == tenant_id)
    if filters.action:
        statement = statement.where(SecurityAuditEvent.action == filters.action)
    if filters.verdict:
        statement = statement.where(SecurityAuditEvent.verdict == filters.verdict)
    if filters.since is not None:
        statement = statement.where(SecurityAuditEvent.created_at >= _utc(filters.since))
    if filters.until is not None:
        statement = statement.where(SecurityAuditEvent.created_at < _utc(filters.until))
    if filters.api_key_id:
        statement = statement.where(SecurityAuditEvent.api_key_id == filters.api_key_id)
    return statement


def event_view(row: SecurityAuditEvent) -> dict[str, Any]:
    return {
        "id": row.id,
        "created_at": isoformat(row.created_at),
        "api_key_id": row.api_key_id,
        "action": row.action,
        "verdict": row.verdict,
        "entity_counts": dict(row.entity_counts_json or {}),
        "latency_ms": row.latency_ms,
        "input_chars": row.input_chars,
        "overhead_ms": row.overhead_ms,
        "request_id": row.request_id,
        "node_id": row.node_id,
    }


def query_events(
    *, tenant_id: str, filters: AuditFilters, limit: int = 50, cursor: int | None = None
) -> dict[str, Any]:
    """Newest-first page of this tenant's events; ``next_cursor`` is the last id served."""
    limit = max(1, min(limit, 500))
    with session_scope() as session:
        if session is None:
            return {"events": [], "next_cursor": None, "total": 0}
        _ensure_for(session)
        counted = _filtered(select(func.count(SecurityAuditEvent.id)), tenant_id, filters)
        total = session.scalar(counted)
        page = _filtered(select(SecurityAuditEvent), tenant_id, filters)
        if cursor is not None:
            page = page.where(SecurityAuditEvent.id < cursor)
        rows = list(session.scalars(page.order_by(SecurityAuditEvent.id.desc()).limit(limit + 1)))
        has_more = len(rows) > limit
        rows = rows[:limit]
        return {
            "events": [event_view(row) for row in rows],
            "next_cursor": rows[-1].id if has_more and rows else None,
            "total": int(total or 0),
        }


def aggregate_events(rows: list[tuple[str, str, dict[str, int] | None]]) -> dict[str, Any]:
    """Fold ``(action, verdict, entity_counts)`` rows into the summary counters."""
    by_action: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    by_entity_type: dict[str, int] = {}
    masked = 0
    for action, verdict, counts in rows:
        by_action[action] = by_action.get(action, 0) + 1
        by_verdict[verdict] = by_verdict.get(verdict, 0) + 1
        entity_total = 0
        if action.startswith(_NON_ENTITY_ACTIONS):
            continue
        for label, count in (counts or {}).items():
            by_entity_type[label] = by_entity_type.get(label, 0) + int(count)
            entity_total += int(count)
        if verdict == "masked" or action == "anonymize" or (
            action == "gateway.chat" and verdict == "flagged"
        ):
            masked += entity_total
    return {
        "events": len(rows),
        "blocked": by_verdict.get("blocked", 0),
        "entities_detected": sum(by_entity_type.values()),
        "entities_masked": masked,
        "by_action": by_action,
        "by_verdict": by_verdict,
        "by_entity_type": by_entity_type,
    }


def summary(*, tenant_id: str, window_hours: int) -> dict[str, Any]:
    since = utcnow() - dt.timedelta(hours=window_hours)
    with session_scope() as session:
        if session is None:
            return aggregate_events([])
        _ensure_for(session)
        rows = session.execute(
            select(
                SecurityAuditEvent.action,
                SecurityAuditEvent.verdict,
                SecurityAuditEvent.entity_counts_json,
            )
            .where(SecurityAuditEvent.tenant_id == tenant_id)
            .where(SecurityAuditEvent.created_at >= since)
        ).all()
        return aggregate_events([(row[0], row[1], row[2]) for row in rows])


class AuditRecorder:
    """``record_event`` bound to one request's tenant, key and request id."""

    def __init__(
        self,
        *,
        tenant_id: str,
        api_key_id: str | None,
        request_id: str,
        node_id: str | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.api_key_id = api_key_id
        self.request_id = request_id
        self.node_id = node_id

    def __call__(self, action: str, verdict: str, **fields: Any) -> bool:
        # Bound identity wins over caller kwargs, so a collision cannot raise.
        fields.setdefault("node_id", self.node_id)
        fields.update(
            action=action,
            verdict=verdict,
            tenant_id=self.tenant_id,
            api_key_id=self.api_key_id,
            request_id=self.request_id,
        )
        return record_event(**fields)

    @contextmanager
    def failing(self, action: str, *, input_chars: int | None = None) -> Iterator[None]:
        """Record an ``error`` event when the wrapped call raises; re-raises."""
        started = time.perf_counter()
        try:
            yield
        except Exception:
            self(
                action,
                "error",
                latency_ms=(time.perf_counter() - started) * 1000,
                input_chars=input_chars,
            )
            raise


def audit_recorder(request: Request, tenant: TenantDependency) -> AuditRecorder:
    """FastAPI dependency: an ``AuditRecorder`` for the current request."""
    header = request.headers.get("x-request-id")
    request_id = header if header and _REQUEST_ID.match(header) else uuid.uuid4().hex
    return AuditRecorder(
        tenant_id=tenant.tenant_id, api_key_id=tenant.api_key_id, request_id=request_id
    )


AuditDependency = Annotated[AuditRecorder, Depends(audit_recorder)]


__all__ = [
    "ACTIONS",
    "VERDICTS",
    "WINDOW_HOURS",
    "AuditDependency",
    "AuditFilters",
    "AuditRecorder",
    "SecurityAuditEvent",
    "aggregate_events",
    "audit_recorder",
    "ensure_security_audit_table",
    "normalize_verdict",
    "query_events",
    "record_event",
    "summary",
]
