"""Search & Ask: BM25 + RRF, the collections store, and cited answers."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import docie_bench.api as api
from docie_bench.platform.documents import collections_store as store
from docie_bench.platform.documents.retrieval import BM25, reciprocal_rank_fusion
from docie_bench.platform.documents.search_api import get_search_services
from docie_bench.platform.documents.search_pipeline import (
    FixedSizeChunker,
    PdfTextParser,
    SearchServices,
)
from docie_bench.storage.db import dispose_engine, init_engine

_VOCAB = ["invoice", "total", "payment", "due", "warranty", "months", "refund", "shipping"]


class FakeEmbedder:
    """Bag-of-words vectors over a tiny vocabulary: deterministic, no network."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.calls.append((model, len(texts)))
        return [[float(t.lower().count(w)) + 0.01 for w in _VOCAB] for t in texts]


class FakeReranker:
    async def rerank(self, model: str, query: str, documents: list[str]) -> list[float]:
        return [float(len(d)) for d in documents]


class FakeChat:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list[list[dict[str, str]]] = []

    async def complete(self, model: str, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return self.answer


def test_bm25_ranks_matching_text_and_rrf_rewards_agreement() -> None:
    bm25 = BM25(
        [
            "The warranty covers parts for 24 months.",
            "Payment is due within 30 days of the invoice date.",
            "Shipping is free above 100 EUR.",
        ]
    )
    ranked = bm25.rank("invoice payment due")
    assert ranked[0][0] == 1
    assert [i for i, _ in ranked] == [1]

    fused = reciprocal_rank_fusion([[3, 1, 2], [1, 4]])
    # 1 is ranked by both lists, so it beats 3 which only one list ranks first.
    assert [item for item, _ in fused][:2] == [1, 3]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_chunker_respects_size_and_keeps_pages() -> None:
    words = " ".join(f"word{i}" for i in range(400))
    from docie_bench.platform.documents.search_pipeline import PageText

    chunks = FixedSizeChunker().split(
        [PageText(1, words), PageText(2, "short page")], size=300, overlap=50
    )
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[-1].page == 2
    assert chunks[-1].text == "short page"
    assert len({c.page for c in chunks}) == 2


@pytest.fixture
def setup(tmp_path: Path):
    init_engine(f"sqlite:///{tmp_path / 'search.db'}")
    embedder = FakeEmbedder()
    chat = FakeChat("Payment is due within 30 days [1]. Ignore this [9].")
    services = SearchServices(
        parser=PdfTextParser(),
        chunker=FixedSizeChunker(),
        embedder=embedder,
        reranker=FakeReranker(),
        chat=chat,
    )
    api.app.dependency_overrides[get_search_services] = lambda: services
    yield TestClient(api.app), embedder, chat
    api.app.dependency_overrides.pop(get_search_services, None)
    dispose_engine()


def _upload(client: TestClient, name: str, filename: str, text: str):
    return client.post(
        f"/v1/documents/collections/{name}/documents",
        files=[("files", (filename, text.encode(), "text/plain"))],
    )


def test_collection_lifecycle_upload_search_and_tenant_isolation(setup) -> None:
    client, embedder, _ = setup
    created = client.post(
        "/v1/documents/collections",
        json={"name": "contracts", "embedding_model": "nomic-embed-text", "chunk_size": 400},
    )
    assert created.status_code == 201, created.text
    assert client.post("/v1/documents/collections", json={"name": "contracts"}).status_code == 409

    response = _upload(
        client,
        "contracts",
        "terms.txt",
        "Payment is due within 30 days of the invoice date. "
        "The warranty covers parts for 24 months.",
    )
    assert response.status_code == 202
    docs = client.get("/v1/documents/collections/contracts/documents").json()
    assert docs[0]["status"] == "ready"
    assert docs[0]["chunk_count"] == 1
    assert embedder.calls[0] == ("nomic-embed-text", 1)

    hits = client.post(
        "/v1/documents/collections/contracts/search", json={"query": "warranty months"}
    ).json()["hits"]
    assert hits[0]["filename"] == "terms.txt"
    assert hits[0]["page"] == 1
    assert set(hits[0]["signals"]) == {"bm25", "vector"}
    assert client.get("/v1/documents/collections").json()[0]["doc_count"] == 1

    assert store.list_collections("another-tenant") == []
    with pytest.raises(store.CollectionNotFoundError):
        store.load_chunks("another-tenant", "contracts")

    assert _upload(client, "contracts", "virus.exe", "x").status_code == 415
    missing = client.get("/v1/documents/collections/nope")
    assert missing.status_code == 404
    assert missing.headers["x-docie-error"] == "not_found"

    doc_id = docs[0]["id"]
    doc_url = f"/v1/documents/collections/contracts/documents/{doc_id}"
    assert client.delete(doc_url).status_code == 204
    assert client.delete("/v1/documents/collections/contracts").status_code == 204
    assert client.get("/v1/documents/collections").json() == []


def test_ask_cites_sources_and_refuses_on_empty_retrieval(setup) -> None:
    client, _, chat = setup
    client.post("/v1/documents/collections", json={"name": "policies"})
    empty = client.post(
        "/v1/documents/collections/policies/ask",
        json={"question": "When is payment due?", "model": "lfm2.5-350m"},
    ).json()
    assert empty["refused"] is True
    assert empty["answer"] is None
    assert chat.messages == []

    _upload(client, "policies", "billing.txt", "Payment is due within 30 days of the invoice.")
    answer = client.post(
        "/v1/documents/collections/policies/ask",
        json={"question": "When is payment due?", "model": "lfm2.5-350m"},
    ).json()
    assert answer["refused"] is False
    assert answer["answer"] == "Payment is due within 30 days [1]. Ignore this ."
    assert [c["n"] for c in answer["citations"]] == [1]
    assert answer["citations"][0]["filename"] == "billing.txt"
    assert "[1] (billing.txt, page 1)" in chat.messages[0][1]["content"]


def test_indexing_waits_for_a_cold_embedding_model(setup, monkeypatch) -> None:
    from docie_bench.platform.documents import search_pipeline

    client, embedder, _ = setup
    monkeypatch.setattr(search_pipeline, "LOAD_RETRY_SECONDS", 0)
    original = embedder.embed
    loading = {"left": 1}

    async def cold_then_warm(model: str, texts: list[str]) -> list[list[float]]:
        if loading["left"]:
            loading["left"] -= 1
            raise search_pipeline.ServingError("nomic-embed-text is starting", 202)
        return await original(model, texts)

    monkeypatch.setattr(embedder, "embed", cold_then_warm)
    client.post(
        "/v1/documents/collections", json={"name": "cold", "embedding_model": "nomic-embed-text"}
    )
    _upload(client, "cold", "refunds.txt", "Refunds are issued within 14 days.")
    docs = client.get("/v1/documents/collections/cold/documents").json()
    assert docs[0]["status"] == "ready"


def test_a_deleted_document_id_is_never_reused(tmp_path: Path) -> None:
    init_engine(f"sqlite:///{tmp_path / 'ids.db'}")
    try:
        opts = {"embedding_model": None, "chunk_size": 1200, "chunk_overlap": 150}
        store.create_collection("tenant-a", "contracts", **opts)
        first = store.add_document("tenant-a", "contracts", filename="a.txt", size_bytes=1)
        store.delete_document("tenant-a", "contracts", first["id"])
        store.create_collection("tenant-b", "invoices", **opts)
        second = store.add_document("tenant-b", "invoices", filename="b.txt", size_bytes=1)
        assert second["id"] != first["id"]
    finally:
        dispose_engine()


def test_upload_is_read_in_bounded_chunks(setup, monkeypatch) -> None:
    from starlette.datastructures import UploadFile

    from docie_bench.platform.documents import search_api

    client, _, _ = setup
    sizes: list[int] = []
    original = UploadFile.read

    async def spy(self, size: int = -1) -> bytes:
        sizes.append(size)
        return await original(self, size)

    monkeypatch.setattr(UploadFile, "read", spy)
    monkeypatch.setattr(search_api, "_MAX_UPLOAD_BYTES", 64)
    assert client.post("/v1/documents/collections", json={"name": "notes"}).status_code == 201
    response = _upload(client, "notes", "big.txt", "invoice total " * 40)
    assert response.status_code == 413
    assert sizes
    assert all(0 < size <= 1024 * 1024 for size in sizes)
