"""POST /v1/documents/embed: chunks, page images or PDFs to vectors."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from docie_bench.platform.documents.embedding import (
    EmbedError,
    EmbedRequest,
    EmbedResponse,
    run_embed,
)
from docie_bench.platform.documents.embedding_models import EmbedModel, list_embed_models
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])


@router.get("/embed/models", response_model=list[EmbedModel])
async def embed_models() -> list[EmbedModel]:
    """Deployed models that answer /embeddings, tagged text / image / document."""
    return await list_embed_models()


@router.post("/embed", response_model=EmbedResponse)
async def embed(payload: EmbedRequest, tenant: TenantDependency) -> Any:
    """Embed texts, chunks or a file: page images for image/document models, else parse + chunk."""
    try:
        return await run_embed(payload, tenant_id=tenant.tenant_id, api_key_id=tenant.api_key_id)
    except EmbedError as failure:
        return failure.response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
