"""Persistence for security policies, scoped per tenant like API keys.

No in-process cache, same reasoning as ``api_key_store``: every replica
resolves a key's policy identically and an edit bites on the next request.
"""

from __future__ import annotations

import datetime as dt
import uuid
import weakref
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Index, String, Table, UniqueConstraint, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.platform.security.policy_engine import (
    MatchedBy,
    PolicySpec,
    StoredPolicy,
    select_policy,
)
from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.models import ApiKeyRecord, isoformat, utcnow

# Arbitrary-but-stable advisory-lock key ("docie security policies").
_POLICY_LOCK_KEY = 0x0D0C1E696
_ENABLED_DEFAULT = sa_text("enabled AND is_default")


class SecurityPolicyRecord(Base):
    """One policy. ``spec_json`` is the full ``PolicySpec``; ``enabled`` and
    ``is_default`` are copied out so the default-uniqueness check is a query."""

    __tablename__ = "security_policies"
    __table_args__ = (
        UniqueConstraint("tenant_id", "name", name="uq_security_policy_name"),
        # At most one enabled default per tenant, enforced by the database so
        # two concurrent writes cannot both pass ``_check_conflicts``.
        Index(
            "uq_security_policy_default",
            "tenant_id",
            unique=True,
            postgresql_where=_ENABLED_DEFAULT,
            sqlite_where=_ENABLED_DEFAULT,
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(64))
    spec_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class PolicyStoreError(RuntimeError):
    pass


class PolicyStorageUnavailableError(PolicyStoreError):
    pass


class PolicyConflictError(PolicyStoreError):
    pass


def ensure_policy_table(engine: Engine) -> bool:
    """Race-safe forward migration, same shape as ``ensure_evaluator_table``."""
    table = SecurityPolicyRecord.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _POLICY_LOCK_KEY}
            )
        existed = sa_inspect(connection).has_table("security_policies")
        connection.execute(CreateTable(table, if_not_exists=True))
        for index in table.indexes:
            connection.execute(CreateIndex(index, if_not_exists=True))
    return not existed


_ENSURED: weakref.WeakSet[Engine] = weakref.WeakSet()


def _ready(session: Session) -> Session:
    """Create the table on first use per engine (init_engine does not know it)."""
    engine = session.get_bind()
    if isinstance(engine, Engine) and engine not in _ENSURED:
        ensure_policy_table(engine)
        _ENSURED.add(engine)
    return session


def _stored(row: SecurityPolicyRecord) -> StoredPolicy:
    updated = row.updated_at
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=dt.UTC)
    spec = PolicySpec.model_validate(row.spec_json)
    return StoredPolicy(id=row.id, spec=spec, updated_at=updated)


def _view(row: SecurityPolicyRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "tenant_id": row.tenant_id,
        **row.spec_json,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _write(row: SecurityPolicyRecord, spec: PolicySpec) -> None:
    row.name = spec.name
    row.spec_json = spec.model_dump(mode="json")
    row.enabled = spec.enabled
    row.is_default = spec.applies_to.default


def _check_conflicts(
    session: Session, spec: PolicySpec, tenant_id: str, exclude_id: str | None
) -> None:
    others = select(SecurityPolicyRecord).where(SecurityPolicyRecord.tenant_id == tenant_id)
    if exclude_id is not None:
        others = others.where(SecurityPolicyRecord.id != exclude_id)
    for row in session.execute(others).scalars():
        if row.name == spec.name:
            raise PolicyConflictError(f"a policy named {spec.name!r} already exists")
        if spec.enabled and spec.applies_to.default and row.enabled and row.is_default:
            raise PolicyConflictError(
                f"policy {row.name!r} is already the default for tenant {tenant_id!r}; "
                "disable it or clear its default flag first"
            )


def _flush(session: Session, tenant_id: str) -> None:
    try:
        session.flush()
    except IntegrityError as exc:
        raise PolicyConflictError(
            f"tenant {tenant_id!r} already has a policy with this name or an enabled default"
        ) from exc


def _owned(session: Session, policy_id: str, scope: str | None) -> SecurityPolicyRecord | None:
    row = session.get(SecurityPolicyRecord, policy_id)
    if row is None or (scope is not None and row.tenant_id != scope):
        return None
    return row


def list_policies(*, tenant_id: str | None = None) -> list[dict[str, Any]]:
    statement = select(SecurityPolicyRecord).order_by(SecurityPolicyRecord.name)
    if tenant_id is not None:
        statement = statement.where(SecurityPolicyRecord.tenant_id == tenant_id)
    with session_scope() as session:
        if session is None:
            return []
        return [_view(row) for row in _ready(session).execute(statement).scalars()]


def get_policy(policy_id: str, *, scope: str | None = None) -> dict[str, Any] | None:
    with session_scope() as session:
        if session is None:
            return None
        row = _owned(_ready(session), policy_id, scope)
        return _view(row) if row else None


def get_stored_policy(policy_id: str, *, scope: str | None = None) -> StoredPolicy | None:
    with session_scope() as session:
        if session is None:
            return None
        row = _owned(_ready(session), policy_id, scope)
        return _stored(row) if row else None


def create_policy(spec: PolicySpec, *, tenant_id: str) -> dict[str, Any]:
    with session_scope() as session:
        if session is None:
            raise PolicyStorageUnavailableError("Security policies require DATABASE_URL")
        _check_conflicts(_ready(session), spec, tenant_id, None)
        row = SecurityPolicyRecord(id=str(uuid.uuid4()), tenant_id=tenant_id)
        _write(row, spec)
        session.add(row)
        _flush(session, tenant_id)
        return _view(row)


def update_policy(
    policy_id: str, spec: PolicySpec, *, scope: str | None = None
) -> dict[str, Any] | None:
    with session_scope() as session:
        if session is None:
            raise PolicyStorageUnavailableError("Security policies require DATABASE_URL")
        row = _owned(_ready(session), policy_id, scope)
        if row is None:
            return None
        _check_conflicts(session, spec, row.tenant_id, row.id)
        _write(row, spec)
        row.updated_at = utcnow()
        _flush(session, row.tenant_id)
        return _view(row)


def delete_policy(policy_id: str, *, scope: str | None = None) -> bool:
    with session_scope() as session:
        if session is None:
            raise PolicyStorageUnavailableError("Security policies require DATABASE_URL")
        row = _owned(_ready(session), policy_id, scope)
        if row is None:
            return False
        session.delete(row)
        return True


def key_info(key_id: str) -> tuple[str, str] | None:
    """``(tenant_id, label)`` of a Studio-issued key, or None."""
    with session_scope() as session:
        if session is None:
            return None
        record = session.get(ApiKeyRecord, key_id)
        return (record.tenant_id, record.label) if record else None


def key_tenants(key_ids: list[str]) -> set[str]:
    """The tenants owning ``key_ids`` (unknown ids contribute nothing)."""
    if not key_ids:
        return set()
    with session_scope() as session:
        if session is None:
            return set()
        return set(
            session.execute(
                select(ApiKeyRecord.tenant_id).where(ApiKeyRecord.id.in_(key_ids))
            ).scalars()
        )


def foreign_key_ids(key_ids: list[str], tenant_id: str) -> list[str]:
    """The ids in ``key_ids`` that are not keys of ``tenant_id``."""
    if not key_ids:
        return []
    with session_scope() as session:
        if session is None:
            return list(key_ids)
        owned = set(
            session.execute(
                select(ApiKeyRecord.id).where(
                    ApiKeyRecord.id.in_(key_ids), ApiKeyRecord.tenant_id == tenant_id
                )
            ).scalars()
        )
    return [key_id for key_id in key_ids if key_id not in owned]


def resolve_policy(
    *, tenant_id: str, key_id: str | None, surface: str | None = None
) -> tuple[StoredPolicy, MatchedBy] | None:
    """The policy governing a request from ``key_id`` (None = env key or anonymous)."""
    with session_scope() as session:
        if session is None:
            return None
        label: str | None = None
        if key_id is not None:
            record = session.get(ApiKeyRecord, key_id)
            label = record.label if record else None
        rows = _ready(session).execute(
            select(SecurityPolicyRecord).where(
                SecurityPolicyRecord.tenant_id == tenant_id,
                SecurityPolicyRecord.enabled.is_(True),
            )
        ).scalars()
        candidates = [_stored(row) for row in rows]
    return select_policy(candidates, key_id=key_id, label=label, surface=surface)


__all__ = [
    "PolicyConflictError",
    "PolicyStorageUnavailableError",
    "PolicyStoreError",
    "SecurityPolicyRecord",
    "create_policy",
    "delete_policy",
    "ensure_policy_table",
    "foreign_key_ids",
    "get_policy",
    "get_stored_policy",
    "key_info",
    "key_tenants",
    "list_policies",
    "resolve_policy",
    "update_policy",
]
