"""Collection search (hybrid + optional rerank) and cited answers over it."""

from __future__ import annotations

import asyncio
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from docie_bench.platform.documents import collections_store as store
from docie_bench.platform.documents.retrieval import CorpusIndex, Hit, hybrid_search
from docie_bench.platform.documents.search_pipeline import SearchServices, ServingError

RERANK_POOL = 30
_CACHE_SIZE = 16
CONTEXT_CHAR_BUDGET = 6000
_CITATION = re.compile(r"\[(\d+)\]")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite every claim with the source number in square brackets, like [1] or [2][3]. "
    "If the sources do not contain the answer, say that the documents do not answer "
    "the question. Do not use outside knowledge. Answer in the language of the question."
)


_cache: OrderedDict[tuple[str, str], tuple[tuple[Any, ...], CorpusIndex]] = OrderedDict()
_cache_lock = threading.Lock()


def _corpus(tenant_id: str, name: str) -> tuple[dict[str, Any], CorpusIndex]:
    """Indexes are rebuilt only when the collection's ready chunks change."""
    collection, version = store.collection_state(tenant_id, name)
    key = (tenant_id, name)
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None and cached[0] == version:
            _cache.move_to_end(key)
            return collection, cached[1]
    _, chunks = store.load_chunks(tenant_id, name)
    corpus = CorpusIndex(chunks)
    with _cache_lock:
        _cache[key] = (version, corpus)
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return collection, corpus


@dataclass
class SearchOutcome:
    collection: dict[str, Any]
    hits: list[Hit]
    warnings: list[str] = field(default_factory=list)


async def search_collection(
    services: SearchServices,
    tenant_id: str,
    name: str,
    query: str,
    *,
    top_k: int,
    rerank_model: str | None = None,
) -> SearchOutcome:
    collection, corpus = await asyncio.to_thread(_corpus, tenant_id, name)
    warnings: list[str] = []
    if not corpus.chunks:
        return SearchOutcome(collection, [], warnings)
    query_vector: np.ndarray | None = None
    model = collection.get("embedding_model")
    if model and corpus.has_vectors:
        try:
            vector = (await services.embedder.embed(model, [query]))[0]
            query_vector = np.asarray(vector, dtype=np.float32)
        except ServingError as exc:
            warnings.append(f"Vector search skipped ({exc}); showing keyword matches only.")
    pool = max(top_k, RERANK_POOL) if rerank_model else top_k
    hits = await asyncio.to_thread(
        hybrid_search, corpus, query, query_vector=query_vector, top_k=pool
    )
    if rerank_model and hits:
        try:
            scores = await services.reranker.rerank(
                rerank_model, query, [h.chunk.text for h in hits]
            )
            for hit, score in zip(hits, scores, strict=True):
                hit.rerank_score = score
            hits.sort(key=lambda h: (-(h.rerank_score or 0.0), h.chunk.id))
        except ServingError as exc:
            warnings.append(f"Rerank skipped ({exc}); showing fused order.")
    return SearchOutcome(collection, hits[:top_k], warnings)


def hit_view(hit: Hit, *, snippet_chars: int = 320) -> dict[str, Any]:
    text = hit.chunk.text
    return {
        "chunk_id": hit.chunk.id,
        "document_id": hit.chunk.document_id,
        "filename": hit.chunk.filename,
        "page": hit.chunk.page,
        "text": text,
        "snippet": text if len(text) <= snippet_chars else text[:snippet_chars].rstrip() + "...",
        "score": round(hit.score, 6),
        "rerank_score": hit.rerank_score,
        "bm25_rank": hit.bm25_rank,
        "vector_rank": hit.vector_rank,
        "signals": hit.signals,
    }


def build_messages(question: str, hits: list[Hit]) -> tuple[list[dict[str, str]], list[Hit]]:
    """Numbered sources within the context budget; returns the sources actually sent."""
    sources: list[Hit] = []
    blocks: list[str] = []
    used = 0
    for hit in hits:
        label = f"[{len(sources) + 1}] ({hit.chunk.filename}, page {hit.chunk.page})"
        block = f"{label}\n{hit.chunk.text}"
        if sources and used + len(block) > CONTEXT_CHAR_BUDGET:
            break
        sources.append(hit)
        blocks.append(block)
        used += len(block)
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return messages, sources


def cited_numbers(answer: str, source_count: int) -> list[int]:
    seen: list[int] = []
    for match in _CITATION.finditer(answer):
        number = int(match.group(1))
        if 1 <= number <= source_count and number not in seen:
            seen.append(number)
    return seen


def strip_invalid_markers(answer: str, source_count: int) -> str:
    return _CITATION.sub(
        lambda m: m.group(0) if 1 <= int(m.group(1)) <= source_count else "", answer
    )


async def ask_collection(
    services: SearchServices,
    tenant_id: str,
    name: str,
    question: str,
    *,
    chat_model: str,
    top_k: int,
    rerank_model: str | None = None,
) -> dict[str, Any]:
    outcome = await search_collection(
        services, tenant_id, name, question, top_k=top_k, rerank_model=rerank_model
    )
    if not outcome.hits:
        return {
            "answer": None,
            "refused": True,
            "reason": "No passage in this collection matches the question, so there is nothing "
            "to answer from.",
            "citations": [],
            "sources": [],
            "model": chat_model,
            "warnings": outcome.warnings,
        }
    messages, sources = build_messages(question, outcome.hits)
    raw = await services.chat.complete(chat_model, messages)
    answer = strip_invalid_markers(_THINK.sub("", raw).strip(), len(sources))
    if not answer:
        raise ServingError(f"{chat_model} returned an empty answer", 502)
    cited = set(cited_numbers(answer, len(sources)))
    source_views = [
        {"n": i, **hit_view(hit), "cited": i in cited} for i, hit in enumerate(sources, start=1)
    ]
    return {
        "answer": answer,
        "refused": False,
        "reason": None,
        "citations": [s for s in source_views if s["cited"]],
        "sources": source_views,
        "model": chat_model,
        "warnings": outcome.warnings,
    }
