"""POST /v1/documents/chunk: parsed text to retrieval-ready chunks."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from docie_bench.platform.documents.chunking.embedder import (
    EmbeddingUnavailableError,
    serving_embedder,
)
from docie_bench.platform.documents.chunking.semantic import Embedder
from docie_bench.platform.documents.chunking.service import (
    ChunkRequest,
    ChunkResponse,
    StrategyView,
    parse_params,
    run_chunking,
    strategy_views,
)
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])

EmbedderFactory = Callable[[str], Embedder]


def get_embedder_factory(tenant: TenantDependency) -> EmbedderFactory:
    """Embedders that bill the caller's tenant; overridable in tests."""
    return partial(serving_embedder, tenant=tenant)


@router.get("/chunk/strategies", response_model=list[StrategyView])
def list_strategies() -> list[StrategyView]:
    return strategy_views()


@router.post("/chunk", response_model=ChunkResponse)
async def chunk_document(
    request: ChunkRequest,
    embedder: Annotated[EmbedderFactory, Depends(get_embedder_factory)],
) -> ChunkResponse:
    """Split ``text``, ``markdown`` or parsed ``pages`` with one strategy."""
    try:
        params = parse_params(request.strategy, request.params)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=[
                {"loc": ["params", *e["loc"]], "msg": e["msg"], "type": e["type"]}
                for e in exc.errors(include_url=False, include_context=False)
            ],
        ) from exc
    try:
        return await run_chunking(request, params, embedder)
    except EmbeddingUnavailableError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
