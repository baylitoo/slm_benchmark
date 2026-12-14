"""Short-lived encrypted vault for reversible anonymization mappings.

A mapping (token -> original value) is sealed with ``studio/key_crypto`` and
stored under an opaque vault token bound to the tenant. SQL when DATABASE_URL
is configured (table ensured lazily, same race-safe shape as the studio
stores), else an in-process dict. Expired, unknown and other-tenant tokens
all read as "not found". Plaintext is never stored: without
``API_KEY_ENCRYPTION_KEY`` storing raises ``KeyEncryptionUnavailableError``.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Callable

from sqlalchemy import Float, String, Table, Text, delete
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.key_crypto import decrypt_secret, encrypt_secret

MIN_TTL_SECONDS = 30
MAX_TTL_SECONDS = 24 * 3600
DEFAULT_TTL_SECONDS = 900

_VAULT_LOCK_KEY = 0x0D0C1EA7

Clock = Callable[[], float]


class AnonymizationVaultEntry(Base):
    __tablename__ = "security_anonymization_vault"

    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    ciphertext: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[float] = mapped_column(Float, index=True)


_ensured: set[str] = set()
_ensure_lock = threading.Lock()
_memory: dict[str, tuple[str, str, float]] = {}
_memory_lock = threading.Lock()


def ensure_vault_table(engine: Engine) -> None:
    """CREATE TABLE IF NOT EXISTS under an advisory lock on PostgreSQL."""
    from sqlalchemy.schema import CreateIndex, CreateTable

    table = AnonymizationVaultEntry.__table__
    assert isinstance(table, Table)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _VAULT_LOCK_KEY}
            )
        if not sa_inspect(connection).has_table(table.name):
            connection.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))


def _ensure(session: Session) -> None:
    engine = session.get_bind()
    assert isinstance(engine, Engine)
    url = str(engine.url)
    if url in _ensured:
        return
    with _ensure_lock:
        if url not in _ensured:
            ensure_vault_table(engine)
            _ensured.add(url)


def clamp_ttl(ttl_seconds: int | None) -> int:
    ttl = DEFAULT_TTL_SECONDS if ttl_seconds is None else int(ttl_seconds)
    return max(MIN_TTL_SECONDS, min(MAX_TTL_SECONDS, ttl))


def store_mapping(
    mapping: dict[str, str],
    *,
    tenant_id: str,
    ttl_seconds: int | None = None,
    now: Clock = time.time,
) -> tuple[str, float]:
    """Seal ``mapping`` and return ``(vault_token, expires_at_epoch)``."""
    sealed = encrypt_secret(json.dumps(mapping, ensure_ascii=False))
    token = "vlt_" + secrets.token_urlsafe(24)
    current = now()
    expires_at = current + clamp_ttl(ttl_seconds)
    with session_scope() as session:
        if session is None:
            with _memory_lock:
                for key in [k for k, v in _memory.items() if v[2] <= current]:
                    del _memory[key]
                _memory[token] = (tenant_id, sealed, expires_at)
            return token, expires_at
        _ensure(session)
        session.execute(
            delete(AnonymizationVaultEntry).where(AnonymizationVaultEntry.expires_at <= current)
        )
        session.add(
            AnonymizationVaultEntry(
                token=token, tenant_id=tenant_id, ciphertext=sealed, expires_at=expires_at
            )
        )
    return token, expires_at


def load_mapping(token: str, *, tenant_id: str, now: Clock = time.time) -> dict[str, str] | None:
    """The mapping for ``token``, or None if unknown, expired or another tenant's."""
    current = now()
    with session_scope() as session:
        if session is None:
            with _memory_lock:
                entry = _memory.get(token)
                if entry is not None and entry[2] <= current:
                    del _memory[token]
                    entry = None
            if entry is None or entry[0] != tenant_id:
                return None
            sealed = entry[1]
        else:
            _ensure(session)
            row = session.get(AnonymizationVaultEntry, token)
            if row is None:
                return None
            if row.expires_at <= current:
                session.delete(row)
                return None
            if row.tenant_id != tenant_id:
                return None
            sealed = row.ciphertext
    mapping = json.loads(decrypt_secret(sealed))
    return {str(k): str(v) for k, v in mapping.items()}
