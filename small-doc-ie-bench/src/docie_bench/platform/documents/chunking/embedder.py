"""Embeddings for semantic chunking, through the same serving path as /v1/embeddings."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from fastapi.responses import JSONResponse

from docie_bench.platform.documents.chunking.semantic import Embedder

if TYPE_CHECKING:
    from docie_bench.security import TenantContext

BATCH_SIZE = 64


class EmbeddingUnavailableError(Exception):
    """The embedding deployment can't answer; ``status_code`` is what the API returns."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


def _error_message(response: JSONResponse) -> str:
    try:
        body: Any = json.loads(bytes(response.body))
    except ValueError:
        return f"HTTP {response.status_code}"
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if body.get("detail"):
            return str(body["detail"])
    return f"HTTP {response.status_code}"


def serving_embedder(model: str, tenant: TenantContext | None = None) -> Embedder:
    """Embed sentences on the deployment ``model`` (resolved like ``/v1/embeddings``).

    Each batch writes an ``embed`` usage-ledger row attributed to ``tenant``.
    """

    async def embed(texts: list[str]) -> list[list[float]]:
        from docie_bench import chat_api
        from docie_bench.agents.api import _client
        from docie_bench.serving import recency

        resolved = await chat_api._resolve_or_error(model)
        if isinstance(resolved, JSONResponse):
            if resolved.status_code == 202:
                raise EmbeddingUnavailableError(
                    f"embedding deployment '{model}' is starting; retry in a few seconds"
                )
            raise EmbeddingUnavailableError(
                f"embedding deployment '{model}' is not available: {_error_message(resolved)}"
            )
        profile = resolved
        headers = {
            "Authorization": f"Bearer {profile.api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            started = time.perf_counter()
            result = await chat_api._post_upstream(
                _client(),
                f"{profile.base_url}/embeddings",
                headers,
                {"model": profile.model, "input": texts[i : i + BATCH_SIZE]},
                profile,
                error_hint=" (is this an embedding deployment?)",
            )
            if tenant is not None:
                chat_api._record_usage_outcome(
                    profile.name, "embed", tenant.tenant_id, started, result, tenant.api_key_id
                )
            if isinstance(result, JSONResponse):
                rejected = 400 <= result.status_code < 500
                raise EmbeddingUnavailableError(
                    f"embedding deployment '{model}' failed: {_error_message(result)}",
                    status_code=422 if rejected else 502,
                )
            data = sorted(result.get("data") or [], key=lambda item: item.get("index", 0))
            vectors.extend([float(x) for x in item["embedding"]] for item in data)
        recency.stamp_served_profile(profile.name)
        return vectors

    return embed
