from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence

from docie_bench.platform.documents.chunking.base import Chunk, normalize_newlines
from docie_bench.platform.documents.chunking.fixed import FixedSizeChunker
from docie_bench.platform.documents.chunking.sentence import sentence_spans

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile of ``values`` (``pct`` in [0, 100])."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = (len(ordered) - 1) * pct / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def semantic_breaks(
    spans: list[tuple[int, int]],
    vectors: list[list[float]],
    *,
    breakpoint_percentile: float,
    max_chars: int,
) -> list[tuple[int, int]]:
    """Group consecutive sentences, breaking where adjacent similarity drops.

    A break goes before sentence ``i`` when the distance ``1 - cos(i-1, i)`` is
    above the ``breakpoint_percentile`` of all adjacent distances, or when
    adding it would push the group over ``max_chars``. Returns the
    ``(first, last)`` sentence index of each group.
    """
    if not spans:
        return []
    distances = [1 - cosine(vectors[i - 1], vectors[i]) for i in range(1, len(spans))]
    cutoff = percentile(distances, breakpoint_percentile)
    groups: list[tuple[int, int]] = []
    first = 0
    for i in range(1, len(spans)):
        topic_shift = distances[i - 1] > cutoff
        too_long = spans[i][1] - spans[first][0] > max_chars
        if topic_shift or too_long:
            groups.append((first, i - 1))
            first = i
    groups.append((first, len(spans) - 1))
    return groups


class SemanticChunker:
    """Splits where the embedding similarity of adjacent sentences drops.

    Async (it calls an embedding deployment), so it doesn't subclass the
    synchronous ``Chunker``; it returns the same ``Chunk`` shape.
    """

    name = "semantic"

    def __init__(
        self, embed: Embedder, breakpoint_percentile: float = 90, max_chars: int = 2000
    ) -> None:
        if not 0 <= breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be in [0, 100]")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.embed = embed
        self.breakpoint_percentile = breakpoint_percentile
        self.max_chars = max_chars
        self.fallback = FixedSizeChunker(size=max_chars, overlap=0)

    async def chunk(self, text: str) -> list[Chunk]:
        text = normalize_newlines(text)
        spans = sentence_spans(text)
        if not spans:
            return []
        vectors = await self.embed([text[s:e] for s, e in spans]) if len(spans) > 1 else [[1.0]]
        if len(vectors) != len(spans):
            raise RuntimeError(
                f"embedding deployment returned {len(vectors)} vectors for {len(spans)} sentences"
            )
        chunks: list[Chunk] = []
        for first, last in semantic_breaks(
            spans,
            vectors,
            breakpoint_percentile=self.breakpoint_percentile,
            max_chars=self.max_chars,
        ):
            start, end = spans[first][0], spans[last][1]
            if end - start > self.max_chars:
                chunks.extend(self.fallback.chunk_span(text[start:end], start))
            else:
                chunks.append(Chunk(text=text[start:end], index=0, start=start, end=end))
        for index, chunk in enumerate(chunks):
            chunk.index = index
        return chunks
