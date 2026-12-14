from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform.documents import chunk_api
from docie_bench.platform.documents.chunking.embedder import EmbeddingUnavailableError


@pytest.fixture
def app() -> Iterator[FastAPI]:
    app = FastAPI()
    app.include_router(chunk_api.router)
    yield app
    app.dependency_overrides.clear()


def test_strategies_list_every_strategy_with_a_params_schema(app: FastAPI) -> None:
    body = TestClient(app).get("/v1/documents/chunk/strategies").json()

    names = [s["name"] for s in body]
    assert names == ["fixed", "sentence", "markdown", "hierarchical", "semantic"]
    fixed = body[0]
    assert set(fixed["params_schema"]["properties"]) == {"unit", "size", "overlap"}
    assert next(s for s in body if s["name"] == "semantic")["needs_embeddings"] is True


def test_chunk_markdown_returns_heading_paths_and_stats(app: FastAPI) -> None:
    md = "# Invoice\n\nTotal due: 120.00 EUR.\n\n## Lines\n\nBolts x2."
    res = TestClient(app).post(
        "/v1/documents/chunk",
        json={"markdown": md, "strategy": "markdown", "params": {"max_size": 400}},
    )

    assert res.status_code == 200
    body = res.json()
    assert [c["heading_path"] for c in body["chunks"]] == [["Invoice"], ["Invoice", "Lines"]]
    assert body["chunks"][0]["id"] == "chunk-0001"
    assert all(md[c["start"] : c["end"]] == c["text"] for c in body["chunks"])
    assert body["stats"]["count"] == 2
    assert body["stats"]["total_tokens_estimate"] == sum(
        c["tokens_estimate"] for c in body["chunks"]
    )


def test_chunk_pages_carry_page_numbers(app: FastAPI) -> None:
    res = TestClient(app).post(
        "/v1/documents/chunk",
        json={
            "pages": [{"page": 1, "text": "Page one text."}, {"page": 2, "text": "Page two."}],
            "strategy": "sentence",
            "params": {"target_size": 15},
        },
    )

    assert [c["page"] for c in res.json()["chunks"]] == [1, 2]


def test_bad_params_and_sources_are_422(app: FastAPI) -> None:
    client = TestClient(app)

    bad_params = client.post(
        "/v1/documents/chunk",
        json={"text": "abc", "strategy": "fixed", "params": {"size": 10, "overlap": 20}},
    )
    two_sources = client.post(
        "/v1/documents/chunk", json={"text": "a", "markdown": "b", "strategy": "fixed"}
    )

    assert bad_params.status_code == 422
    assert bad_params.json()["detail"][0]["loc"][0] == "params"
    assert two_sources.status_code == 422


def test_semantic_uses_the_injected_embedder(app: FastAPI) -> None:
    seen: list[str] = []

    def factory(model: str):  # type: ignore[no-untyped-def]
        seen.append(model)

        async def embed(texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] if "pay" in t.lower() else [0.0, 1.0] for t in texts]

        return embed

    app.dependency_overrides[chunk_api.get_embedder_factory] = lambda: factory
    res = TestClient(app).post(
        "/v1/documents/chunk",
        json={
            "text": "Pay in 30 days. Payment by wire. Office in Lyon. Visitors sign in.",
            "strategy": "semantic",
            "params": {"model": "embeddinggemma-2", "breakpoint_percentile": 50},
        },
    )

    assert res.status_code == 200
    assert len(res.json()["chunks"]) == 2
    assert seen == ["embeddinggemma-2"]


def test_semantic_without_a_usable_embedding_deployment_explains_why(app: FastAPI) -> None:
    def factory(model: str):  # type: ignore[no-untyped-def]
        async def embed(texts: list[str]) -> list[list[float]]:
            raise EmbeddingUnavailableError(f"embedding deployment '{model}' is not available")

        return embed

    app.dependency_overrides[chunk_api.get_embedder_factory] = lambda: factory
    client = TestClient(app)

    no_model = client.post(
        "/v1/documents/chunk", json={"text": "A. B.", "strategy": "semantic", "params": {}}
    )
    down = client.post(
        "/v1/documents/chunk",
        json={"text": "A. B.", "strategy": "semantic", "params": {"model": "lfm2.5-350m"}},
    )

    assert no_model.status_code == 422
    assert "embedding deployment" in no_model.json()["detail"]
    assert down.status_code == 409
    assert "lfm2.5-350m" in down.json()["detail"]


def test_serving_embedder_turns_a_cold_deployment_into_a_retryable_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from fastapi.responses import JSONResponse

    from docie_bench import chat_api
    from docie_bench.platform.documents.chunking.embedder import serving_embedder

    async def loading(model: str) -> JSONResponse:
        return JSONResponse({"status": "loading"}, status_code=202)

    monkeypatch.setattr(chat_api, "_resolve_or_error", loading)

    with pytest.raises(EmbeddingUnavailableError, match="starting") as exc:
        asyncio.run(serving_embedder("store:embeddinggemma-2")(["a", "b"]))
    assert exc.value.status_code == 409


def test_serving_embedder_batches_and_keeps_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json

    import httpx

    from docie_bench import chat_api
    from docie_bench.agents import api as agents_api
    from docie_bench.llm.model_profiles import ModelProfile
    from docie_bench.platform.documents.chunking.embedder import serving_embedder

    profile = ModelProfile(
        name="embeddinggemma-2",
        model="embeddinggemma-2.gguf",
        base_url="http://embed.internal:8081/v1",
        api_key="local",
        retry_max_attempts=1,
    )
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        inputs = json.loads(request.content)["input"]
        data = [
            {"index": i, "embedding": [float(text.split()[-1])]} for i, text in enumerate(inputs)
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    async def resolved(model: str) -> ModelProfile:
        return profile

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(chat_api, "_resolve_or_error", resolved)
    monkeypatch.setattr(agents_api, "_client", lambda: client)

    texts = [f"sentence {i}" for i in range(70)]
    vectors = asyncio.run(serving_embedder("embeddinggemma-2")(texts))

    assert vectors == [[float(i)] for i in range(70)]
    assert urls == ["http://embed.internal:8081/v1/embeddings"] * 2


def test_serving_embedder_records_an_embed_usage_row_per_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    import httpx

    from docie_bench import chat_api
    from docie_bench.agents import api as agents_api
    from docie_bench.llm.model_profiles import ModelProfile
    from docie_bench.platform.documents.chunking.embedder import serving_embedder
    from docie_bench.security import TenantContext
    from docie_bench.studio import usage_store

    profile = ModelProfile(
        name="embeddinggemma-2",
        model="embeddinggemma-2.gguf",
        base_url="http://embed.internal:8081/v1",
        api_key="local",
        retry_max_attempts=1,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0]}], "usage": {"prompt_tokens": 3}},
        )

    async def resolved(model: str) -> ModelProfile:
        return profile

    calls: list[dict[str, object]] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(chat_api, "_resolve_or_error", resolved)
    monkeypatch.setattr(agents_api, "_client", lambda: client)
    monkeypatch.setattr(usage_store, "record_usage", lambda **kw: calls.append(kw) or True)

    tenant = TenantContext(tenant_id="acme", authenticated=True, api_key_id="key-1")
    asyncio.run(serving_embedder("embeddinggemma-2", tenant=tenant)(["one sentence"]))

    assert [(c["surface"], c["tenant_id"], c["api_key_id"]) for c in calls] == [
        ("embed", "acme", "key-1")
    ]
    assert calls[0]["prompt_tokens"] == 3
