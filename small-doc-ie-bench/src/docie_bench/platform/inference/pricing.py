"""Per-tenant price book: frontier reference prices, surface mapping, self-hosted cost.

Seeded with public list prices (USD, standard tier) as a reference; every
number is meant to be edited to the tenant's own contract. Stored as one JSON
row per tenant in ``inference_price_books``.
"""

from __future__ import annotations

import datetime as dt
import weakref
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import JSON, DateTime, String, Table
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.schema import CreateTable

from docie_bench.storage.db import Base, session_scope
from docie_bench.studio.models import utcnow
from docie_bench.studio.usage_store import SURFACES

_PRICE_BOOK_LOCK_KEY = 0x0D0C1E2B

PRICES_AS_OF = "2026-12-14"
OPENAI_SOURCE = "https://developers.openai.com/api/docs/pricing"
ANTHROPIC_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
ECB_SOURCE = (
    "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/"
    "euro_reference_exchange_rates/html/eurofxref-graph-usd.en.html"
)


class PriceBookRecord(Base):
    __tablename__ = "inference_price_books"

    tenant_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    book_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FrontierPrice(BaseModel):
    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._:-]+$")
    label: str = Field(min_length=1, max_length=120)
    provider: str = Field(default="", max_length=80)
    unit: Literal["tokens", "requests"] = "tokens"
    # USD per 1M tokens (unit=tokens) or per 1k requests (unit=requests).
    input_usd: float = Field(default=0.0, ge=0)
    output_usd: float = Field(default=0.0, ge=0)
    source: str = Field(default="", max_length=500)
    as_of: str = Field(default="", max_length=32)


class SelfHostedCost(BaseModel):
    # Cost of one server per month, in the book currency.
    server_month: float = Field(default=0.0, ge=0)
    nodes: int = Field(default=1, ge=1, le=10_000)


class PriceBook(BaseModel):
    currency: str = Field(default="EUR", min_length=3, max_length=3)
    # 1 unit of `currency` = usd_per_unit USD (ECB reference rate for EUR).
    usd_per_unit: float = Field(default=1.0, gt=0)
    fx_source: str = Field(default="", max_length=500)
    prices: list[FrontierPrice]
    # surface -> price id; a missing/empty surface is left unpriced.
    surface_map: dict[str, str | None] = Field(default_factory=dict)
    # deployment -> price id, overrides surface_map.
    deployment_map: dict[str, str] = Field(default_factory=dict)
    self_hosted: SelfHostedCost = Field(default_factory=SelfHostedCost)
    note: str = "Reference list prices -- edit to your contract."

    @model_validator(mode="after")
    def _check_refs(self) -> PriceBook:
        ids = [p.id for p in self.prices]
        if len(ids) != len(set(ids)):
            raise ValueError("price ids must be unique")
        known = set(ids)
        unknown_surfaces = set(self.surface_map) - set(SURFACES)
        if unknown_surfaces:
            raise ValueError(f"unknown surfaces: {sorted(unknown_surfaces)}")
        for ref in [*self.surface_map.values(), *self.deployment_map.values()]:
            if ref and ref not in known:
                raise ValueError(f"unknown price id: {ref!r}")
        return self


def _price(
    price_id: str, label: str, provider: str, input_usd: float, output_usd: float, source: str
) -> FrontierPrice:
    return FrontierPrice(
        id=price_id,
        label=label,
        provider=provider,
        input_usd=input_usd,
        output_usd=output_usd,
        source=source,
        as_of=PRICES_AS_OF,
    )


def default_price_book() -> PriceBook:
    """Standard-tier list prices verified on ``PRICES_AS_OF``; rerank is left unpriced."""
    return PriceBook(
        currency="EUR",
        usd_per_unit=1.082,
        fx_source=f"ECB reference rate 2026-12-11 ({ECB_SOURCE})",
        prices=[
            _price("gpt-6.3-astra", "GPT-6.3 Astra", "OpenAI", 8.0, 40.0, OPENAI_SOURCE),
            _price("gpt-5.4-mini", "GPT-5.4 mini", "OpenAI", 0.75, 4.50, OPENAI_SOURCE),
            _price("gpt-5.4-nano", "GPT-5.4 nano", "OpenAI", 0.20, 1.25, OPENAI_SOURCE),
            _price(
                "text-embedding-3-small", "text-embedding-3-small", "OpenAI", 0.02, 0.0,
                OPENAI_SOURCE,
            ),
            _price(
                "text-embedding-3-large", "text-embedding-3-large", "OpenAI", 0.13, 0.0,
                OPENAI_SOURCE,
            ),
            _price("claude-opus-5.5", "Claude Opus 5.5", "Anthropic", 4.0, 20.0, ANTHROPIC_SOURCE),
            _price(
                "claude-sonnet-5.5", "Claude Sonnet 5.5", "Anthropic", 2.0, 10.0, ANTHROPIC_SOURCE
            ),
            _price(
                "claude-haiku-5.5", "Claude Haiku 5.5", "Anthropic", 0.10, 0.50, ANTHROPIC_SOURCE
            ),
        ],
        surface_map={
            "chat": "gpt-5.4-mini",
            "extract": "gpt-5.4-mini",
            "agent": "gpt-5.4-mini",
            "decide": "gpt-5.4-nano",
            "embed": "text-embedding-3-small",
            "rerank": None,
        },
    )


class PriceBookUnavailableError(RuntimeError):
    """Saving a price book needs DATABASE_URL."""


def ensure_price_book_table(bind: Engine | Connection) -> None:
    table = PriceBookRecord.__table__
    assert isinstance(table, Table)
    if isinstance(bind, Engine):
        with bind.begin() as connection:
            ensure_price_book_table(connection)
        return
    if bind.dialect.name == "postgresql":
        bind.execute(sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _PRICE_BOOK_LOCK_KEY})
    bind.execute(CreateTable(table, if_not_exists=True))


_ensured: weakref.WeakSet[Engine] = weakref.WeakSet()


def _ensure_once(connection: Connection) -> None:
    if connection.engine not in _ensured:
        ensure_price_book_table(connection)
        _ensured.add(connection.engine)


def load_price_book(tenant_id: str) -> tuple[PriceBook, bool]:
    """The tenant's saved book (``persisted=True``) or the reference defaults."""
    with session_scope() as session:
        if session is None:
            return default_price_book(), False
        _ensure_once(session.connection())
        row = session.get(PriceBookRecord, tenant_id)
        if row is None:
            return default_price_book(), False
        return PriceBook.model_validate(row.book_json), True


def save_price_book(tenant_id: str, book: PriceBook) -> PriceBook:
    with session_scope() as session:
        if session is None:
            raise PriceBookUnavailableError("Saving prices requires DATABASE_URL")
        _ensure_once(session.connection())
        row = session.get(PriceBookRecord, tenant_id)
        payload = book.model_dump(mode="json")
        if row is None:
            session.add(PriceBookRecord(tenant_id=tenant_id, book_json=payload))
        else:
            row.book_json = payload
            row.updated_at = utcnow()
    return book


def reset_price_book(tenant_id: str) -> PriceBook:
    with session_scope() as session:
        if session is not None:
            _ensure_once(session.connection())
            row = session.get(PriceBookRecord, tenant_id)
            if row is not None:
                session.delete(row)
    return default_price_book()
