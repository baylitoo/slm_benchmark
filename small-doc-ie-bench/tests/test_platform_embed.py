"""/v1/documents/embed: model modality tagging, text/chunk/page-image embedding."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.agents.api import configure_http_transport
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents import embed_api, embedding
from docie_bench.platform.documents.embedding_models import embed_models
from docie_bench.serving.profile_resolver import ProfileResolutionError

TEXT = ModelProfile(
    name="embeddinggemma-2", model="embeddinggemma-2", base_url="http://emb/v1", api_key="k"
)
PAGES = ModelProfile(
    name="colqwen2.5-v0.2", model="colqwen2.5", base_url="http://pages/v1", api_key="k"
)



def _deployment(name: str, runtime: str) -> dict:
    return {"spec": {"name": name, "launch": {"runtime": runtime}}, "state": "ready"}


DEPLOYMENTS = [
    _deployment("embeddinggemma-2", "dense_embedding"),
    _deployment("colqwen2.5-v0.2", "external"),
    _deployment("lfm2.5-colbert-350m", "multi_vector"),
    _deployment("lfm2.5-350m", "llama_cpp"),
]
PDF = {"filename": "invoice.pdf", "content_b64": base64.b64encode(b"%PDF-1.7").decode()}
STORE = [
    {"name": "embeddinggemma-2", "family": "embeddinggemma2"},
    {"name": "lfm2.5-colbert-350m", "family": "multi_vector"},
    {"name": "lfm2.5-350m", "family": "lfm2"},
]


def test_models_are_filtered_and_tagged_by_modality() -> None:
    models = {m.name: m.modality for m in embed_models(DEPLOYMENTS, STORE)}
    assert models == {"embeddinggemma-2": "text", "colqwen2.5-v0.2": "document"}


@pytest.fixture
def api(monkeypatch) -> tuple[TestClient, list[httpx.Request]]:
    def fake_resolver(*, model_profile: str | None = None, **_: object) -> ModelProfile:
        if model_profile == TEXT.name:
            return TEXT
        if model_profile == PAGES.name:
            return PAGES
        raise ProfileResolutionError(f"model {model_profile!r} is not routable")

    async def fake_models():
        return embed_models(DEPLOYMENTS, STORE)

    monkeypatch.setattr("docie_bench.chat_api.resolve_extraction_profile", fake_resolver)
    monkeypatch.setattr(embedding, "list_embed_models", fake_models)
    monkeypatch.setattr(embedding.chat_api, "_record_usage_outcome", lambda *a, **k: None)

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        body = json.loads(request.content)
        if "messages" in body:
            data = [{"index": 0, "embedding": [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]}]
        else:
            indexes = reversed(range(len(body["input"])))
            data = [{"index": i, "embedding": [3.0, 4.0, 0.0]} for i in indexes]
        return httpx.Response(200, json={"object": "list", "data": data})

    configure_http_transport(httpx.MockTransport(handler))
    app = FastAPI()
    app.include_router(embed_api.router)
    yield TestClient(app), captured
    configure_http_transport(None)


def test_chunks_embed_in_one_batch_and_keep_their_source(api) -> None:
    client, captured = api
    response = client.post(
        "/v1/documents/embed",
        json={
            "model": TEXT.name,
            "chunks": [
                {"chunk_id": "c1", "text": "Invoice INV-2041 total 5400 EUR", "page": 1},
                {"id": "c2", "text": "Payment due within 30 days", "page_start": 2},
            ],
            "return_vectors": False,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["modality"] == "text"
    assert body["strategy"] == "chunks"
    assert body["dimensions"] == 3
    assert [i["source"] for i in body["items"]] == [
        {"kind": "chunk", "page": 1, "chunk_id": "c1"},
        {"kind": "chunk", "page": 2, "chunk_id": "c2"},
    ]
    assert body["items"][0]["vector"] is None
    assert body["items"][0]["norm"] == 5.0
    sent = json.loads(captured[0].content)
    assert len(captured) == 1
    assert sent["model"] == "embeddinggemma-2"
    assert len(sent["input"]) == 2


def test_auto_mode_embeds_page_images_for_a_document_model(api, monkeypatch) -> None:
    client, captured = api
    monkeypatch.setattr(
        embedding,
        "render_pages",
        lambda raw, name, max_pages: (
            [(1, "data:image/png;base64,AAA"), (2, "data:image/png;base64,BBB")],
            5,
        ),
    )
    response = client.post(
        "/v1/documents/embed",
        json={
            "model": PAGES.name,
            "file": PDF,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["modality"] == "document"
    assert body["strategy"] == "page_images"
    assert [i["source"]["page"] for i in body["items"]] == [1, 2]
    assert body["items"][0]["multi_vector_shape"] == [3, 2]
    assert body["pages_total"] == 5
    assert body["truncated"] is True
    part = json.loads(captured[0].content)["messages"][0]["content"][0]
    assert part["image_url"]["url"] == "data:image/png;base64,AAA"


def test_text_model_falls_back_to_parse_and_fixed_chunks(api, monkeypatch) -> None:
    client, captured = api
    monkeypatch.setattr(
        embedding, "parse_pages", lambda raw, name: [(1, "word " * 300), (2, "total 5400 EUR")]
    )
    response = client.post(
        "/v1/documents/embed",
        json={
            "model": TEXT.name,
            "file": PDF,
            "chunk_size": 500,
            "chunk_overlap": 50,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "parse_chunk"
    chunk_ids = [i["source"]["chunk_id"] for i in body["items"]]
    assert chunk_ids == ["p1-c1", "p1-c2", "p1-c3", "p1-c4", "p2-c1"]
    assert "messages" not in json.loads(captured[0].content)


def test_unknown_model_is_a_404_in_openai_shape(api) -> None:
    client, _ = api
    response = client.post("/v1/documents/embed", json={"model": "nope", "texts": ["a"]})
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "model_not_found"


def test_split_fixed_overlaps_and_respects_size() -> None:
    pieces = embedding.split_fixed("alpha beta gamma delta " * 50, 200, 40)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)


def test_page_images_with_a_text_model_is_a_clear_400(api) -> None:
    client, captured = api
    response = client.post(
        "/v1/documents/embed", json={"model": TEXT.name, "mode": "pages", "file": PDF}
    )
    assert response.status_code == 400
    assert "text embedding model" in response.json()["detail"]
    assert captured == []


def test_models_route_lists_deployments(monkeypatch) -> None:
    async def fake_deployments():
        return DEPLOYMENTS

    async def fake_store():
        return STORE

    monkeypatch.setattr("docie_bench.inngest.serving_api.list_deployments", fake_deployments)
    monkeypatch.setattr("docie_bench.inngest.serving_api.list_store", fake_store)
    app = FastAPI()
    app.include_router(embed_api.router)
    response = TestClient(app).get("/v1/documents/embed/models")
    assert response.status_code == 200
    assert [(m["name"], m["modality"]) for m in response.json()] == [
        ("colqwen2.5-v0.2", "document"),
        ("embeddinggemma-2", "text"),
    ]


def test_store_selector_and_replica_alias_keep_the_document_modality(monkeypatch) -> None:
    replica = {
        "spec": {
            "name": "page-retriever-2",
            "launch": {"runtime": "llamacpp", "alias": "colpali-store"},
        },
        "state": "ready",
    }
    store = [{"name": "colpali-store", "family": "embedding", "source": "vidore/colqwen2.5-v0.2"}]
    models = embed_models([replica], store)
    assert [(m.name, m.modality) for m in models] == [("page-retriever-2", "document")]

    async def fake_models():
        return models

    monkeypatch.setattr(embedding, "list_embed_models", fake_models)
    assert asyncio.run(embedding._modality_of("store:colpali-store")) == "document"


def test_multipage_tiff_embeds_every_frame_up_to_the_cap() -> None:
    import io

    from PIL import Image

    frames = [Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue")]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="TIFF", save_all=True, append_images=frames[1:])
    pages, total = embedding.render_pages(buffer.getvalue(), "scan.tiff", max_pages=2)
    assert [page for page, _ in pages] == [1, 2]
    assert total == 3
