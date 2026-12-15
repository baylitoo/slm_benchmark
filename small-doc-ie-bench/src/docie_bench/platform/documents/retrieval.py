"""Hybrid retrieval: BM25 + vector cosine, fused with reciprocal-rank fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from docie_bench.platform.documents.collections_store import ChunkRecord

_TOKEN = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.casefold()) if len(token) > 1 or token.isdigit()]


class BM25:
    """Okapi BM25 over a fixed corpus (k1=1.5, b=0.75)."""

    def __init__(self, corpus: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs = [Counter(tokenize(text)) for text in corpus]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._avg = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(doc.keys())
        n = len(self._docs)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out: list[float] = []
        for doc, length in zip(self._docs, self._lengths, strict=True):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * (length / self._avg if self._avg else 0.0))
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    score += self._idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Indices with a positive score, best first (ties by index)."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored


class VectorIndex(Protocol):
    """Nearest-neighbour lookup over unit vectors. pgvector is the scale path."""

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]: ...


class NumpyVectorIndex:
    """Brute-force cosine over normalized float32 rows; fine to ~100k chunks."""

    def __init__(self, vectors: Sequence[np.ndarray | None]) -> None:
        self._positions = [i for i, v in enumerate(vectors) if v is not None]
        dims = {v.shape[0] for v in vectors if v is not None}
        if self._positions and len(dims) == 1:
            self._matrix: np.ndarray | None = np.vstack(
                [vectors[i] for i in self._positions]  # type: ignore[misc]
            )
        else:
            self._matrix = None

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._matrix is None or query.shape[0] != self._matrix.shape[1]:
            return []
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        sims = self._matrix @ (query.astype(np.float32) / norm)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self._positions[int(i)], float(sims[int(i)])) for i in order]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], *, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score = sum 1/(k + rank), rank 1-based."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


@dataclass
class Hit:
    chunk: ChunkRecord
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None
    signals: list[str] = field(default_factory=list)


class CorpusIndex:
    """A collection's chunks with their BM25 and vector indexes, built once."""

    def __init__(self, chunks: Sequence[ChunkRecord], index: VectorIndex | None = None) -> None:
        self.chunks = list(chunks)
        self.bm25 = BM25([c.text for c in self.chunks])
        self.has_vectors = any(c.vector is not None for c in self.chunks)
        self.vectors: VectorIndex = index or NumpyVectorIndex([c.vector for c in self.chunks])


def hybrid_search(
    corpus: CorpusIndex,
    query: str,
    *,
    query_vector: np.ndarray | None,
    top_k: int,
    candidates: int = 50,
) -> list[Hit]:
    """BM25 and (when a query vector exists) cosine candidates, RRF-fused."""
    chunks = corpus.chunks
    if not chunks or not query.strip():
        return []
    lexical = [i for i, _ in corpus.bm25.rank(query)[:candidates]]
    semantic: list[int] = []
    if query_vector is not None:
        semantic = [i for i, _ in corpus.vectors.search(query_vector, candidates)]
    lex_rank = {item: rank for rank, item in enumerate(lexical, start=1)}
    vec_rank = {item: rank for rank, item in enumerate(semantic, start=1)}
    hits: list[Hit] = []
    for item, score in reciprocal_rank_fusion([r for r in (lexical, semantic) if r])[:top_k]:
        signals = [n for n, ranks in (("bm25", lex_rank), ("vector", vec_rank)) if item in ranks]
        hits.append(
            Hit(
                chunk=chunks[item],
                score=score,
                bm25_rank=lex_rank.get(item),
                vector_rank=vec_rank.get(item),
                signals=signals,
            )
        )
    return hits
