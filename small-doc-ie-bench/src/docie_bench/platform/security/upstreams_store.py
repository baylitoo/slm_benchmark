"""Per-tenant privacy-gateway upstreams (frontier providers).

The provider API key is encrypted with ``studio.key_crypto`` and is
write-only: views carry ``has_api_key`` and a 4-character hint, never the key.
"""

from __future__ import annotations

import datetime as dt
import uuid
import weakref
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import JSON, Boolean, DateTime, String, Table, Text, UniqueConstraint, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from docie_bench.platform.security.gateway import Upstream
from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.key_crypto import decrypt_secret, encrypt_secret
from docie_bench.studio.models import isoformat, utcnow

UpstreamKind = Literal["openai", "anthropic", "mistral", "openai_compatible"]

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "mistral": "https://api.mistral.ai/v1",
}
RESERVED_NAMES = {"upstreams"}

# Arbitrary-but-stable advisory-lock key ("docie gateway upstreams").
_LOCK_KEY = 0x0D0C1E6A7


class GatewayUpstreamRecord(Base):
    __tablename__ = "security_gateway_upstreams"
    __table_args__ = (UniqueConstraint("tenant_id", "name", name="uq_gateway_upstream_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32))
    base_url: Mapped[str] = mapped_column(String(512))
    api_key_ciphertext: Mapped[str | None] = mapped_column(Text, nullable=True)
    api_key_hint: Mapped[str | None] = mapped_column(String(8), nullable=True)
    default_model: Mapped[str | None] = mapped_column(String(256), nullable=True)
    allowed_models_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    drop_unsupported_params: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class UpstreamSpec(BaseModel):
    """Create/update body. ``api_key``: omitted keeps the stored key, ``""`` clears it."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    kind: UpstreamKind
    base_url: str | None = Field(default=None, max_length=512)
    api_key: str | None = Field(default=None, max_length=4096)
    default_model: str | None = Field(default=None, max_length=256)
    allowed_models: list[str] = Field(default_factory=list, max_length=100)
    # Drop sampling params the target model rejects (gateway.UNSUPPORTED_PARAMS).
    # Unset means: on for Anthropic, off otherwise.
    drop_unsupported_params: bool | None = None

    @field_validator("name")
    @classmethod
    def _not_reserved(cls, value: str) -> str:
        if value in RESERVED_NAMES:
            raise ValueError(f"{value!r} is a reserved name")
        return value

    @model_validator(mode="after")
    def _base_url(self) -> UpstreamSpec:
        url = (self.base_url or "").strip().rstrip("/") or DEFAULT_BASE_URLS.get(self.kind, "")
        if not url:
            raise ValueError("base_url is required for an openai_compatible upstream")
        if not url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an http(s) URL")
        self.base_url = url
        self.allowed_models = [m.strip() for m in self.allowed_models if m.strip()]
        self.default_model = (self.default_model or "").strip() or None
        if self.drop_unsupported_params is None:
            self.drop_unsupported_params = self.kind == "anthropic"
        return self


class UpstreamStoreError(RuntimeError):
    pass


class UpstreamStorageUnavailableError(UpstreamStoreError):
    pass


class UpstreamConflictError(UpstreamStoreError):
    pass


def ensure_upstream_table(engine: Engine) -> bool:
    """Race-safe forward migration, same shape as ``ensure_evaluator_table``."""
    from sqlalchemy.schema import CreateIndex, CreateTable

    table = GatewayUpstreamRecord.__table__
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


def _ready(session: Session) -> Session:
    engine = session.get_bind()
    if isinstance(engine, Engine) and engine not in _ENSURED:
        ensure_upstream_table(engine)
        _ENSURED.add(engine)
    return session


def _view(row: GatewayUpstreamRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "kind": row.kind,
        "base_url": row.base_url,
        "default_model": row.default_model,
        "allowed_models": list(row.allowed_models_json or []),
        "drop_unsupported_params": bool(row.drop_unsupported_params),
        "has_api_key": row.api_key_ciphertext is not None,
        "api_key_hint": row.api_key_hint,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _write(row: GatewayUpstreamRecord, spec: UpstreamSpec) -> None:
    row.name = spec.name
    row.kind = spec.kind
    row.base_url = spec.base_url or ""
    row.default_model = spec.default_model
    row.allowed_models_json = list(spec.allowed_models)
    row.drop_unsupported_params = bool(spec.drop_unsupported_params)
    if spec.api_key is not None:
        key = spec.api_key.strip()
        row.api_key_ciphertext = encrypt_secret(key) if key else None
        row.api_key_hint = f"…{key[-4:]}" if len(key) >= 8 else ("…" if key else None)


def _row(session: Session, tenant_id: str, name: str) -> GatewayUpstreamRecord | None:
    return (
        _ready(session)
        .execute(
            select(GatewayUpstreamRecord).where(
                GatewayUpstreamRecord.tenant_id == tenant_id, GatewayUpstreamRecord.name == name
            )
        )
        .scalar_one_or_none()
    )


def list_upstreams(*, tenant_id: str) -> list[dict[str, Any]]:
    with session_scope() as session:
        if session is None:
            return []
        rows = _ready(session).execute(
            select(GatewayUpstreamRecord)
            .where(GatewayUpstreamRecord.tenant_id == tenant_id)
            .order_by(GatewayUpstreamRecord.name)
        )
        return [_view(row) for row in rows.scalars()]


def get_upstream(name: str, *, tenant_id: str) -> dict[str, Any] | None:
    with session_scope() as session:
        if session is None:
            return None
        row = _row(session, tenant_id, name)
        return _view(row) if row else None


def create_upstream(spec: UpstreamSpec, *, tenant_id: str) -> dict[str, Any]:
    with session_scope() as session:
        if session is None:
            raise UpstreamStorageUnavailableError("Gateway upstreams require DATABASE_URL")
        if _row(session, tenant_id, spec.name) is not None:
            raise UpstreamConflictError(f"an upstream named {spec.name!r} already exists")
        row = GatewayUpstreamRecord(id=str(uuid.uuid4()), tenant_id=tenant_id)
        _write(row, spec)
        session.add(row)
        session.flush()
        return _view(row)


def update_upstream(name: str, spec: UpstreamSpec, *, tenant_id: str) -> dict[str, Any] | None:
    if spec.name != name:
        raise UpstreamStoreError("an upstream cannot be renamed")
    with session_scope() as session:
        if session is None:
            raise UpstreamStorageUnavailableError("Gateway upstreams require DATABASE_URL")
        row = _row(session, tenant_id, name)
        if row is None:
            return None
        _write(row, spec)
        row.updated_at = utcnow()
        session.flush()
        return _view(row)


def delete_upstream(name: str, *, tenant_id: str) -> bool:
    with session_scope() as session:
        if session is None:
            raise UpstreamStorageUnavailableError("Gateway upstreams require DATABASE_URL")
        row = _row(session, tenant_id, name)
        if row is None:
            return False
        session.delete(row)
        return True


def resolve_upstream(name: str, *, tenant_id: str) -> Upstream | None:
    """The upstream with its key decrypted, for forwarding only."""
    with session_scope() as session:
        if session is None:
            return None
        row = _row(session, tenant_id, name)
        if row is None:
            return None
        return Upstream(
            name=row.name,
            kind=row.kind,
            base_url=row.base_url,
            api_key=decrypt_secret(row.api_key_ciphertext) if row.api_key_ciphertext else None,
            default_model=row.default_model,
            allowed_models=tuple(row.allowed_models_json or ()),
            drop_unsupported_params=bool(row.drop_unsupported_params),
        )
