"""Collections, indexing, search and cited Q&A under /v1/documents/collections."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, model_validator

from docie_bench.platform.documents import collections_store as store
from docie_bench.platform.documents.rag import ask_collection, hit_view, search_collection
from docie_bench.platform.documents.search_pipeline import (
    Caller,
    SearchServices,
    ServingError,
    default_services,
    index_document,
)
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])

_DOMAIN_404 = {"X-Docie-Error": "not_found"}
_ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_READ_CHUNK_BYTES = 1024 * 1024
_NAME = r"^[a-z0-9][a-z0-9_-]{0,63}$"


def get_search_services(tenant: TenantDependency) -> SearchServices:
    return default_services(Caller(tenant.tenant_id, tenant.api_key_id))


ServicesDependency = Annotated[SearchServices, Depends(get_search_services)]


class CollectionCreate(BaseModel):
    name: str = Field(pattern=_NAME)
    description: str = ""
    embedding_model: str | None = Field(
        default=None, description="Embedding deployment; omit for keyword-only search."
    )
    chunk_size: int = Field(default=1200, ge=200, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> CollectionCreate:
        if self.chunk_overlap >= self.chunk_size // 2:
            raise ValueError("chunk_overlap must be less than half of chunk_size")
        return self


class CollectionUpdate(BaseModel):
    description: str


class CollectionView(BaseModel):
    name: str
    description: str
    embedding_model: str | None
    chunk_size: int
    chunk_overlap: int
    doc_count: int
    chunk_count: int
    created_at: str | None
    updated_at: str | None


class DocumentView(BaseModel):
    id: int
    filename: str
    size_bytes: int
    status: str
    error: str | None
    pages: int
    chunk_count: int
    created_at: str | None
    updated_at: str | None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    rerank_model: str | None = None


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    page: int
    text: str
    snippet: str
    score: float
    rerank_score: float | None
    bm25_rank: int | None
    vector_rank: int | None
    signals: list[str]


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    warnings: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    model: str = Field(min_length=1, description="Chat deployment that writes the answer.")
    top_k: int = Field(default=6, ge=1, le=20)
    rerank_model: str | None = None


class AskSource(SearchHit):
    n: int
    cited: bool


class AskResponse(BaseModel):
    answer: str | None
    refused: bool
    reason: str | None
    citations: list[AskSource]
    sources: list[AskSource]
    model: str
    warnings: list[str]


def _store_error(exc: store.CollectionStoreError) -> HTTPException:
    if isinstance(exc, store.CollectionNotFoundError):
        return HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404)
    if isinstance(exc, store.CollectionConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, store.CollectionUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def _serving_error(exc: ServingError) -> HTTPException:
    if exc.status_code == 202:
        return HTTPException(status_code=503, detail=f"{exc} The model is loading; retry shortly.")
    if exc.status_code == 404:
        return HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404)
    if exc.status_code == 400:
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


@router.get("/collections", response_model=list[CollectionView])
def list_collections(tenant: TenantDependency) -> list[dict[str, Any]]:
    return store.list_collections(tenant.tenant_id)


@router.post("/collections", response_model=CollectionView, status_code=201)
def create_collection(payload: CollectionCreate, tenant: TenantDependency) -> dict[str, Any]:
    try:
        return store.create_collection(
            tenant.tenant_id,
            payload.name,
            description=payload.description,
            embedding_model=payload.embedding_model,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.get("/collections/{name}", response_model=CollectionView)
def get_collection(name: str, tenant: TenantDependency) -> dict[str, Any]:
    try:
        return store.get_collection(tenant.tenant_id, name)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.patch("/collections/{name}", response_model=CollectionView)
def update_collection(
    name: str, payload: CollectionUpdate, tenant: TenantDependency
) -> dict[str, Any]:
    try:
        return store.update_collection(tenant.tenant_id, name, description=payload.description)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.delete("/collections/{name}", status_code=204)
def delete_collection(name: str, tenant: TenantDependency) -> None:
    try:
        store.delete_collection(tenant.tenant_id, name)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.post("/collections/{name}/documents", response_model=list[DocumentView], status_code=202)
async def upload_documents(
    name: str,
    files: Annotated[list[UploadFile], File()],
    background: BackgroundTasks,
    tenant: TenantDependency,
    services: ServicesDependency,
) -> list[dict[str, Any]]:
    """Accept PDF/TXT/MD files; each is parsed, chunked and embedded in the background."""
    try:
        collection = store.get_collection(tenant.tenant_id, name)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc
    staged: list[tuple[str, Path, int]] = []
    try:
        for upload in files:
            filename = Path(upload.filename or "document").name
            suffix = Path(filename).suffix.lower()
            if suffix not in _ALLOWED_SUFFIXES:
                raise HTTPException(
                    status_code=415,
                    detail=f"{filename}: only PDF, TXT and MD files can be indexed",
                )
            # Stream to disk in bounded chunks: chunked uploads carry no Content-Length.
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                staged.append((filename, Path(tmp.name), 0))
                size = 0
                while chunk := await upload.read(_READ_CHUNK_BYTES):
                    size += len(chunk)
                    if size > _MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail=f"{filename} is larger than 50 MB"
                        )
                    tmp.write(chunk)
            staged[-1] = (filename, Path(tmp.name), size)
    except HTTPException:
        for _, path, _ in staged:
            path.unlink(missing_ok=True)
        raise
    created: list[dict[str, Any]] = []
    for position, (filename, path, size) in enumerate(staged):
        try:
            doc = store.add_document(tenant.tenant_id, name, filename=filename, size_bytes=size)
        except store.CollectionStoreError as exc:
            for _, leftover, _ in staged[position:]:
                leftover.unlink(missing_ok=True)
            raise _store_error(exc) from exc
        created.append(doc)
        background.add_task(
            index_document,
            services,
            document_id=doc["id"],
            path=path,
            embedding_model=collection["embedding_model"],
            chunk_size=collection["chunk_size"],
            chunk_overlap=collection["chunk_overlap"],
        )
    return created


@router.get("/collections/{name}/documents", response_model=list[DocumentView])
def list_documents(name: str, tenant: TenantDependency) -> list[dict[str, Any]]:
    try:
        return store.list_documents(tenant.tenant_id, name)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.delete("/collections/{name}/documents/{document_id}", status_code=204)
def delete_document(name: str, document_id: int, tenant: TenantDependency) -> None:
    try:
        store.delete_document(tenant.tenant_id, name, document_id)
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc


@router.post("/collections/{name}/search", response_model=SearchResponse)
async def search(
    name: str, payload: SearchRequest, tenant: TenantDependency, services: ServicesDependency
) -> dict[str, Any]:
    """Hybrid BM25 + vector search, reciprocal-rank fused, optionally reranked."""
    try:
        outcome = await search_collection(
            services,
            tenant.tenant_id,
            name,
            payload.query,
            top_k=payload.top_k,
            rerank_model=payload.rerank_model,
        )
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc
    return {
        "query": payload.query,
        "hits": [hit_view(hit) for hit in outcome.hits],
        "warnings": outcome.warnings,
    }


@router.post("/collections/{name}/ask", response_model=AskResponse)
async def ask(
    name: str, payload: AskRequest, tenant: TenantDependency, services: ServicesDependency
) -> dict[str, Any]:
    """Answer from the collection with [n] citations; refuses when nothing is retrieved."""
    try:
        return await ask_collection(
            services,
            tenant.tenant_id,
            name,
            payload.question,
            chat_model=payload.model,
            top_k=payload.top_k,
            rerank_model=payload.rerank_model,
        )
    except store.CollectionStoreError as exc:
        raise _store_error(exc) from exc
    except ServingError as exc:
        raise _serving_error(exc) from exc
