"""Search collections, their documents and chunks (text + page + vector) in SQL."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Table,
    Text,
    UniqueConstraint,
    delete,
    func,
    select,
)
from sqlalchemy import text as sa_text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from docie_bench.storage.db import Base, isoformat, session_scope

# Arbitrary-but-stable advisory-lock key ("docie search collections v1").
_SEARCH_LOCK_KEY = 0x0D0C5EA1


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class SearchCollection(Base):
    __tablename__ = "search_collections"
    # sqlite_autoincrement: a deleted row's id is never handed out again, so a
    # background indexing job can never write into a newer row.
    __table_args__ = (
        UniqueConstraint("tenant_id", "name", name="uq_search_collection_name"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    name: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text, default="")
    # Immutable once created: stored vectors are only comparable to queries
    # embedded by the same model.
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    chunk_size: Mapped[int] = mapped_column(Integer, default=1200)
    chunk_overlap: Mapped[int] = mapped_column(Integer, default=150)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class SearchDocument(Base):
    __tablename__ = "search_documents"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(
        ForeignKey("search_collections.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(300))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="indexing")
    error_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    pages: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class SearchChunk(Base):
    __tablename__ = "search_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(Integer, index=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("search_documents.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    page: Mapped[int] = mapped_column(Integer, default=1)
    text: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # L2-normalized float32 bytes; NULL when the collection has no embedding model.
    vector: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    dim: Mapped[int] = mapped_column(Integer, default=0)


_TABLES = (SearchCollection, SearchDocument, SearchChunk)
_ensured: set[int] = set()


def ensure_search_tables(engine: Engine) -> None:
    """Race-safe CREATE IF NOT EXISTS, run lazily once per engine."""
    if id(engine) in _ensured:
        return
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                sa_text("SELECT pg_advisory_xact_lock(:key)"), {"key": _SEARCH_LOCK_KEY}
            )
        for model in _TABLES:
            table = model.__table__
            assert isinstance(table, Table)
            connection.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))
    _ensured.add(id(engine))


class CollectionStoreError(RuntimeError):
    pass


class CollectionUnavailableError(CollectionStoreError):
    pass


class CollectionConflictError(CollectionStoreError):
    pass


class CollectionNotFoundError(CollectionStoreError):
    pass


@dataclass(frozen=True)
class ChunkRecord:
    id: int
    document_id: int
    filename: str
    ordinal: int
    page: int
    text: str
    vector: np.ndarray | None


@dataclass(frozen=True)
class NewChunk:
    page: int
    text: str
    metadata: dict[str, Any]
    vector: list[float] | None = None


def _session(session: Session | None) -> Session:
    if session is None:
        raise CollectionUnavailableError("Search collections require DATABASE_URL")
    ensure_search_tables(session.get_bind())  # type: ignore[arg-type]
    return session


def _collection(session: Session, tenant_id: str, name: str) -> SearchCollection:
    row = session.execute(
        select(SearchCollection).where(
            SearchCollection.tenant_id == tenant_id, SearchCollection.name == name
        )
    ).scalar_one_or_none()
    if row is None:
        raise CollectionNotFoundError(f"collection {name!r} does not exist")
    return row


def _collection_view(session: Session, row: SearchCollection) -> dict[str, Any]:
    doc_count, chunk_count = session.execute(
        select(
            func.count(SearchDocument.id),
            func.coalesce(func.sum(SearchDocument.chunk_count), 0),
        ).where(SearchDocument.collection_id == row.id)
    ).one()
    return {
        "name": row.name,
        "description": row.description,
        "embedding_model": row.embedding_model,
        "chunk_size": row.chunk_size,
        "chunk_overlap": row.chunk_overlap,
        "doc_count": int(doc_count),
        "chunk_count": int(chunk_count),
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def _document_view(row: SearchDocument) -> dict[str, Any]:
    return {
        "id": row.id,
        "filename": row.filename,
        "size_bytes": row.size_bytes,
        "status": row.status,
        "error": row.error_text,
        "pages": row.pages,
        "chunk_count": row.chunk_count,
        "created_at": isoformat(row.created_at),
        "updated_at": isoformat(row.updated_at),
    }


def create_collection(
    tenant_id: str,
    name: str,
    *,
    description: str = "",
    embedding_model: str | None,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    with session_scope() as raw:
        session = _session(raw)
        row = SearchCollection(
            tenant_id=tenant_id,
            name=name,
            description=description,
            embedding_model=embedding_model or None,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        session.add(row)
        try:
            session.flush()
        except IntegrityError as exc:
            raise CollectionConflictError(f"collection {name!r} already exists") from exc
        return _collection_view(session, row)


def list_collections(tenant_id: str) -> list[dict[str, Any]]:
    with session_scope() as raw:
        if raw is None:
            return []
        session = _session(raw)
        rows = session.execute(
            select(SearchCollection)
            .where(SearchCollection.tenant_id == tenant_id)
            .order_by(SearchCollection.name)
        ).scalars()
        return [_collection_view(session, row) for row in rows]


def get_collection(tenant_id: str, name: str) -> dict[str, Any]:
    with session_scope() as raw:
        session = _session(raw)
        return _collection_view(session, _collection(session, tenant_id, name))


def update_collection(tenant_id: str, name: str, *, description: str) -> dict[str, Any]:
    with session_scope() as raw:
        session = _session(raw)
        row = _collection(session, tenant_id, name)
        row.description = description
        session.flush()
        return _collection_view(session, row)


def delete_collection(tenant_id: str, name: str) -> None:
    with session_scope() as raw:
        session = _session(raw)
        row = _collection(session, tenant_id, name)
        # Explicit order: SQLite does not enforce FK cascades by default.
        session.execute(delete(SearchChunk).where(SearchChunk.collection_id == row.id))
        session.execute(delete(SearchDocument).where(SearchDocument.collection_id == row.id))
        session.delete(row)


def add_document(tenant_id: str, name: str, *, filename: str, size_bytes: int) -> dict[str, Any]:
    with session_scope() as raw:
        session = _session(raw)
        collection = _collection(session, tenant_id, name)
        row = SearchDocument(
            collection_id=collection.id,
            filename=filename,
            size_bytes=size_bytes,
            status="indexing",
        )
        session.add(row)
        session.flush()
        return _document_view(row)


def list_documents(tenant_id: str, name: str) -> list[dict[str, Any]]:
    with session_scope() as raw:
        session = _session(raw)
        collection = _collection(session, tenant_id, name)
        rows = session.execute(
            select(SearchDocument)
            .where(SearchDocument.collection_id == collection.id)
            .order_by(SearchDocument.created_at.desc(), SearchDocument.id.desc())
        ).scalars()
        return [_document_view(row) for row in rows]


def delete_document(tenant_id: str, name: str, document_id: int) -> None:
    with session_scope() as raw:
        session = _session(raw)
        collection = _collection(session, tenant_id, name)
        row = session.get(SearchDocument, document_id)
        if row is None or row.collection_id != collection.id:
            raise CollectionNotFoundError(f"document {document_id} is not in {name!r}")
        session.execute(delete(SearchChunk).where(SearchChunk.document_id == row.id))
        session.delete(row)


def mark_document_failed(document_id: int, error: str) -> None:
    with session_scope() as raw:
        session = _session(raw)
        row = session.get(SearchDocument, document_id)
        if row is not None:
            row.status = "failed"
            row.error_text = error[:2000]


def store_chunks(document_id: int, pages: int, chunks: list[NewChunk]) -> None:
    """Replace a document's chunks and mark it ready, in one transaction."""
    with session_scope() as raw:
        session = _session(raw)
        doc = session.get(SearchDocument, document_id)
        if doc is None:  # deleted while indexing
            return
        session.execute(delete(SearchChunk).where(SearchChunk.document_id == document_id))
        for ordinal, chunk in enumerate(chunks):
            blob, dim = _pack(chunk.vector)
            session.add(
                SearchChunk(
                    collection_id=doc.collection_id,
                    document_id=document_id,
                    ordinal=ordinal,
                    page=chunk.page,
                    text=chunk.text,
                    metadata_json=chunk.metadata,
                    vector=blob,
                    dim=dim,
                )
            )
        doc.status = "ready"
        doc.error_text = None
        doc.pages = pages
        doc.chunk_count = len(chunks)


def collection_state(tenant_id: str, name: str) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """The collection view plus a cheap version that changes whenever its ready chunks do."""
    with session_scope() as raw:
        session = _session(raw)
        collection = _collection(session, tenant_id, name)
        ready, latest = session.execute(
            select(func.count(SearchDocument.id), func.max(SearchDocument.updated_at)).where(
                SearchDocument.collection_id == collection.id,
                SearchDocument.status == "ready",
            )
        ).one()
        view = _collection_view(session, collection)
        return view, (collection.id, int(ready), str(latest), view["chunk_count"])


def load_chunks(tenant_id: str, name: str) -> tuple[dict[str, Any], list[ChunkRecord]]:
    """The collection view plus every chunk of its ready documents."""
    with session_scope() as raw:
        session = _session(raw)
        collection = _collection(session, tenant_id, name)
        rows = session.execute(
            select(SearchChunk, SearchDocument.filename)
            .join(SearchDocument, SearchDocument.id == SearchChunk.document_id)
            .where(
                SearchChunk.collection_id == collection.id,
                SearchDocument.status == "ready",
            )
            .order_by(SearchChunk.id)
        ).all()
        records = [
            ChunkRecord(
                id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                ordinal=chunk.ordinal,
                page=chunk.page,
                text=chunk.text,
                vector=_unpack(chunk.vector, chunk.dim),
            )
            for chunk, filename in rows
        ]
        return _collection_view(session, collection), records


def _pack(vector: list[float] | None) -> tuple[bytes | None, int]:
    if vector is None:
        return None, 0
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if norm > 0:
        array = array / norm
    return array.tobytes(), int(array.shape[0])


def _unpack(blob: bytes | None, dim: int) -> np.ndarray | None:
    if blob is None or dim <= 0:
        return None
    return np.frombuffer(blob, dtype=np.float32, count=dim)
