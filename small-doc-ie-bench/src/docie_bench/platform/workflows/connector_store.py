"""Output connectors (``workflow_connectors``) and their delivery log
(``workflow_connector_deliveries``).

Secrets are encrypted with ``studio.key_crypto`` (``API_KEY_ENCRYPTION_KEY``)
and never leave this module except as a decrypted ``Connector`` handed to
``delivery.deliver``. The delivery log keeps size and hash, never the payload.
Tables are created on first use (race-safe), so ``init_engine`` needs no edit.

Connectors are strictly per tenant: every lookup is by ``(tenant_id, name)``
and nothing here ever crosses tenants, operator keys included.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Table, Text, UniqueConstraint, select
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.platform.workflows.delivery import (
    SECRET_FIELDS,
    Connector,
    DeliveryContext,
    DeliveryResult,
    check_destination,
    deliver,
    validate_config,
)
from docie_bench.storage.db import Base, isoformat, session_scope
from docie_bench.studio.key_crypto import decrypt_secret, encrypt_secret

_LOCK_KEY = 0x0D0C1E11


class ConnectorStoreError(RuntimeError):
    pass


class ConnectorStoreUnavailableError(ConnectorStoreError):
    pass


class ConnectorConflictError(ConnectorStoreError):
    pass


class ConnectorNotFoundError(ConnectorStoreError):
    pass


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class WorkflowConnectorRow(Base):
    __tablename__ = "workflow_connectors"
    __table_args__ = (UniqueConstraint("tenant_id", "name", name="uq_workflow_connector_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True, default="anonymous")
    kind: Mapped[str] = mapped_column(String(16))
    description: Mapped[str] = mapped_column(Text, default="")
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    secret_ciphertext: Mapped[str | None] = mapped_column(Text, nullable=True)
    secret_fields_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    last_status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    last_delivery_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WorkflowDeliveryRow(Base):
    __tablename__ = "workflow_connector_deliveries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    connector_id: Mapped[str] = mapped_column(String(64), index=True)
    connector_name: Mapped[str] = mapped_column(String(64), index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    test: Mapped[int] = mapped_column(Integer, default=0)
    workflow: Mapped[str | None] = mapped_column(String(128), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    step_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target: Mapped[str] = mapped_column(Text, default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    response_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )


_ensured: set[int] = set()
_ensure_lock = threading.Lock()


def ensure_connector_tables(engine: Engine) -> None:
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _LOCK_KEY})
        for model in (WorkflowConnectorRow, WorkflowDeliveryRow):
            table = model.__table__
            assert isinstance(table, Table)
            connection.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))


def _ready(session: Session | None) -> Session:
    if session is None:
        raise ConnectorStoreUnavailableError("Connectors need a database (set DATABASE_URL).")
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    with _ensure_lock:
        if id(engine) not in _ensured:
            ensure_connector_tables(engine)
            _ensured.add(id(engine))
    return session


def _view(row: WorkflowConnectorRow) -> dict[str, Any]:
    return {
        "name": row.name,
        "kind": row.kind,
        "description": row.description or "",
        "config": row.config_json or {},
        "secrets_set": sorted(row.secret_fields_json or []),
        "last_status": row.last_status,
        "last_delivery_at": isoformat(row.last_delivery_at),
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _find(session: Session, name: str, tenant_id: str) -> WorkflowConnectorRow:
    query = select(WorkflowConnectorRow).where(
        WorkflowConnectorRow.tenant_id == tenant_id, WorkflowConnectorRow.name == name
    )
    row = session.execute(query).scalar_one_or_none()
    if row is None:
        raise ConnectorNotFoundError(f"connector {name!r} does not exist")
    return row


def _check_secret_keys(kind: str, secrets: dict[str, str | None]) -> None:
    unknown = sorted(set(secrets) - set(SECRET_FIELDS.get(kind, ())))
    if unknown:
        raise ConnectorStoreError(f"unknown secret field(s) for {kind}: {unknown}")


# Secrets a connector cannot work without (S3 must never use ambient credentials).
_REQUIRED_SECRETS: dict[str, tuple[str, ...]] = {"s3": ("secret_access_key",)}


def _check_required(kind: str, secrets: dict[str, str]) -> None:
    missing = [k for k in _REQUIRED_SECRETS.get(kind, ()) if not secrets.get(k)]
    if missing:
        raise ConnectorStoreError(f"{kind} connectors need secret(s): {missing}")


def _seal(secrets: dict[str, str]) -> str | None:
    # Encrypt before any session work: a missing API_KEY_ENCRYPTION_KEY fails
    # the request instead of storing a connector with credentials dropped.
    return encrypt_secret(json.dumps(secrets)) if secrets else None


def create_connector(
    *,
    tenant_id: str,
    name: str,
    kind: str,
    config: dict[str, Any],
    secrets: dict[str, str | None] | None = None,
    description: str = "",
) -> dict[str, Any]:
    normalized = validate_config(kind, config)
    check_destination(kind, normalized)
    given = secrets or {}
    _check_secret_keys(kind, given)
    kept = {k: v for k, v in given.items() if v}
    _check_required(kind, kept)
    ciphertext = _seal(kept)
    with session_scope() as raw:
        session = _ready(raw)
        now = utcnow()
        row = WorkflowConnectorRow(
            id=f"con_{uuid.uuid4().hex}",
            name=name,
            tenant_id=tenant_id,
            kind=kind,
            description=description,
            config_json=normalized,
            secret_ciphertext=ciphertext,
            secret_fields_json=sorted(kept),
            created_at=now,
            updated_at=now,
        )
        session.add(row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise ConnectorConflictError(f"connector {name!r} already exists") from exc
        return _view(row)


def update_connector(
    name: str,
    *,
    tenant_id: str,
    config: dict[str, Any],
    secrets: dict[str, str | None] | None = None,
    clear_secrets: list[str] | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Replace the config. A secret left blank keeps its stored value; list it
    in ``clear_secrets`` to remove it."""
    given = secrets or {}
    with session_scope() as raw:
        session = _ready(raw)
        row = _find(session, name, tenant_id)
        normalized = validate_config(row.kind, config)
        check_destination(row.kind, normalized)
        _check_secret_keys(row.kind, {**given, **dict.fromkeys(clear_secrets or [])})
        changed = {k: v for k, v in given.items() if v}
        if changed or clear_secrets:
            current = _open(row)
            current.update(changed)
            for key in clear_secrets or []:
                current.pop(key, None)
            _check_required(row.kind, current)
            row.secret_ciphertext = _seal(current)
            row.secret_fields_json = sorted(current)
        row.config_json = normalized
        if description is not None:
            row.description = description
        row.updated_at = utcnow()
        session.flush()
        return _view(row)


def _open(row: WorkflowConnectorRow) -> dict[str, str]:
    if not row.secret_ciphertext:
        return {}
    opened = json.loads(decrypt_secret(row.secret_ciphertext))
    return {str(k): str(v) for k, v in opened.items()}


def list_connectors(tenant_id: str) -> list[dict[str, Any]]:
    with session_scope() as raw:
        session = _ready(raw)
        query = (
            select(WorkflowConnectorRow)
            .where(WorkflowConnectorRow.tenant_id == tenant_id)
            .order_by(WorkflowConnectorRow.name)
        )
        return [_view(row) for row in session.execute(query).scalars()]


def get_connector(name: str, *, tenant_id: str) -> dict[str, Any]:
    with session_scope() as raw:
        return _view(_find(_ready(raw), name, tenant_id))


def load_connector(name: str, *, tenant_id: str) -> Connector:
    """The connector with decrypted secrets, for ``delivery.deliver`` only."""
    with session_scope() as raw:
        row = _find(_ready(raw), name, tenant_id)
        return Connector(
            name=row.name, kind=row.kind, config=dict(row.config_json or {}), secrets=_open(row)
        )


def delete_connector(name: str, *, tenant_id: str) -> None:
    with session_scope() as raw:
        session = _ready(raw)
        session.delete(_find(session, name, tenant_id))


def record_delivery(
    name: str, ctx: DeliveryContext, result: DeliveryResult, *, tenant_id: str
) -> dict[str, Any]:
    with session_scope() as raw:
        session = _ready(raw)
        connector = _find(session, name, tenant_id)
        now = utcnow()
        row = WorkflowDeliveryRow(
            id=f"dlv_{uuid.uuid4().hex}",
            connector_id=connector.id,
            connector_name=connector.name,
            tenant_id=connector.tenant_id,
            kind=connector.kind,
            status=result.status,
            test=int(ctx.test),
            workflow=ctx.workflow,
            run_id=ctx.run_id,
            step_id=ctx.step_id,
            target=result.target,
            attempts=result.attempts,
            response_status=result.response_status,
            bytes=result.bytes,
            sha256=result.sha256,
            duration_ms=result.duration_ms,
            error=result.error,
            created_at=now,
        )
        session.add(row)
        connector.last_status = result.status
        connector.last_delivery_at = now
        session.flush()
        return _delivery_view(row)


def _delivery_view(row: WorkflowDeliveryRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "connector": row.connector_name,
        "kind": row.kind,
        "status": row.status,
        "test": bool(row.test),
        "workflow": row.workflow,
        "run_id": row.run_id,
        "step_id": row.step_id,
        "target": row.target,
        "attempts": row.attempts,
        "response_status": row.response_status,
        "bytes": row.bytes,
        "sha256": row.sha256,
        "duration_ms": row.duration_ms,
        "error": row.error,
        "created_at": isoformat(row.created_at),
    }


def list_deliveries(
    *, tenant_id: str, connector: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    with session_scope() as raw:
        session = _ready(raw)
        query = (
            select(WorkflowDeliveryRow)
            .where(WorkflowDeliveryRow.tenant_id == tenant_id)
            .order_by(WorkflowDeliveryRow.created_at.desc())
        )
        if connector:
            query = query.where(WorkflowDeliveryRow.connector_name == connector)
        return [_delivery_view(row) for row in session.execute(query.limit(limit)).scalars()]


async def deliver_and_log(
    name: str, payload: Any, ctx: DeliveryContext, *, tenant_id: str
) -> dict[str, Any]:
    """Deliver through ``tenant_id``'s connector ``name`` and log it: the API
    and the workflow ``deliver`` step both go through here."""
    connector = load_connector(name, tenant_id=tenant_id)
    result = await deliver(connector, payload, ctx)
    logged = record_delivery(name, ctx, result, tenant_id=tenant_id)
    return {**result.model_dump(), "delivery_id": logged["id"]}


def deliver_step_runner(
    tenant_id: str, error_type: type[Exception] = RuntimeError
) -> Callable[[dict[str, Any]], Awaitable[Any]]:
    """Runner for a ``deliver`` workflow step, bound to the run's tenant.

    Params: ``connector`` (name), ``payload`` (usually ``{{steps.<id>.output}}``),
    optional ``workflow``, ``run_id``, ``step_id``, ``filename``. The executor
    must build it with the run's own ``tenant_id``; the connector is resolved
    in that tenant only, whatever key the worker runs under.
    """

    async def run(params: dict[str, Any]) -> Any:
        name = str(params.get("connector") or "").strip()
        if not name:
            raise error_type("deliver step needs a 'connector' name")
        ctx = DeliveryContext(
            workflow=str(params.get("workflow") or "workflow"),
            run_id=params.get("run_id") or None,
            step_id=params.get("step_id") or None,
            filename=params.get("filename") or None,
        )
        try:
            outcome = await deliver_and_log(name, params.get("payload"), ctx, tenant_id=tenant_id)
        except ConnectorStoreError as exc:
            raise error_type(str(exc)) from exc
        if outcome["status"] != "succeeded":
            raise error_type(f"delivery to '{name}' failed: {outcome.get('error')}")
        return outcome

    return run
