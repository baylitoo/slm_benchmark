"""Strategy registry, request/response shapes and stats for POST /v1/documents/chunk."""

from __future__ import annotations

import statistics
import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from docie_bench.platform.documents.chunking.base import (
    CHARS_PER_TOKEN,
    Chunk,
    estimate_tokens,
    normalize_newlines,
)
from docie_bench.platform.documents.chunking.fixed import FixedSizeChunker
from docie_bench.platform.documents.chunking.hierarchical import HierarchicalChunker
from docie_bench.platform.documents.chunking.markdown import MarkdownHeadingChunker
from docie_bench.platform.documents.chunking.semantic import Embedder, SemanticChunker
from docie_bench.platform.documents.chunking.sentence import SentenceChunker

MAX_INPUT_CHARS = 2_000_000
PAGE_SEPARATOR = "\n\n"
HISTOGRAM_BUCKETS = 8

Unit = Literal["chars", "tokens"]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unit: Unit = Field("chars", description="Unit of every size parameter (tokens are ~4 chars).")

    def chars(self, value: int) -> int:
        return value * CHARS_PER_TOKEN if self.unit == "tokens" else value


class FixedParams(_Params):
    size: int = Field(1000, ge=1, le=200_000, description="Window size.")
    overlap: int = Field(100, ge=0, description="Shared with the previous window.")

    @model_validator(mode="after")
    def _overlap_below_size(self) -> FixedParams:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


class HierarchicalParams(_Params):
    max_size: int = Field(2000, ge=1, le=200_000, description="Largest section subtree kept whole.")
    overlap: int = Field(100, ge=0, description="Overlap of the fixed-window fallback.")

    @model_validator(mode="after")
    def _overlap_below_size(self) -> HierarchicalParams:
        if self.overlap >= self.max_size:
            raise ValueError("overlap must be smaller than max_size")
        return self


class SentenceParams(_Params):
    target_size: int = Field(1000, ge=1, le=200_000, description="Pack sentences up to this size.")
    overlap_sentences: int = Field(0, ge=0, le=10, description="Sentences repeated across chunks.")


class MarkdownParams(_Params):
    max_size: int = Field(
        2000, ge=1, le=200_000, description="Sections above this are sentence-packed."
    )


class SemanticParams(_Params):
    model: str | None = Field(None, description="Embedding deployment that embeds each sentence.")
    breakpoint_percentile: float = Field(
        90,
        ge=50,
        le=99,
        description="Split where adjacent-sentence distance exceeds this percentile.",
    )
    max_size: int = Field(2000, ge=1, le=200_000, description="Hard cap per chunk.")


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str
    description: str
    params: type[_Params]
    needs_embeddings: bool = False


STRATEGIES: dict[str, Strategy] = {
    s.name: s
    for s in (
        Strategy(
            "fixed",
            "Fixed size",
            "Windows of a fixed size with overlap. Predictable sizes; ignores structure.",
            FixedParams,
        ),
        Strategy(
            "sentence",
            "Sentence packing",
            "Whole sentences packed up to a target size. Never cuts mid-sentence.",
            SentenceParams,
        ),
        Strategy(
            "markdown",
            "Markdown headings",
            "One chunk per heading, with its heading path as metadata.",
            MarkdownParams,
        ),
        Strategy(
            "hierarchical",
            "Hierarchical",
            "Keeps a heading's whole subtree together when it fits; opens it otherwise.",
            HierarchicalParams,
        ),
        Strategy(
            "semantic",
            "Semantic",
            "Splits where the topic shifts, measured by sentence embeddings from a deployed "
            "embedding model.",
            SemanticParams,
            needs_embeddings=True,
        ),
    )
}


class StrategyView(BaseModel):
    name: str
    label: str
    description: str
    needs_embeddings: bool
    params_schema: dict[str, Any]


def strategy_views() -> list[StrategyView]:
    return [
        StrategyView(
            name=s.name,
            label=s.label,
            description=s.description,
            needs_embeddings=s.needs_embeddings,
            params_schema=s.params.model_json_schema(),
        )
        for s in STRATEGIES.values()
    ]


class PageInput(BaseModel):
    """One page of /v1/documents/parse output; extra fields are ignored."""

    page: int | None = None
    text: str | None = None
    markdown: str | None = None


class ChunkRequest(BaseModel):
    text: str | None = Field(None, max_length=MAX_INPUT_CHARS)
    markdown: str | None = Field(None, max_length=MAX_INPUT_CHARS)
    pages: list[PageInput] | None = None
    strategy: str = "sentence"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_source(self) -> ChunkRequest:
        given = [k for k in ("text", "markdown", "pages") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("send exactly one of 'text', 'markdown' or 'pages'")
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"unknown strategy '{self.strategy}'; one of: {', '.join(STRATEGIES)}"
            )
        return self


class ChunkOut(BaseModel):
    id: str
    text: str
    start: int
    end: int
    page: int | None = None
    heading_path: list[str] | None = None
    tokens_estimate: int


class HistogramBucket(BaseModel):
    lo: int
    hi: int
    count: int


class ChunkStats(BaseModel):
    strategy: str
    count: int
    input_chars: int
    total_chars: int
    min_chars: int
    max_chars: int
    mean_chars: float
    median_chars: float
    total_tokens_estimate: int
    histogram: list[HistogramBucket]
    elapsed_ms: float


class ChunkResponse(BaseModel):
    chunks: list[ChunkOut]
    stats: ChunkStats


@dataclass
class Source:
    text: str
    page_starts: list[int] | None = None
    page_numbers: list[int] | None = None

    def page_of(self, offset: int) -> int | None:
        if not self.page_starts or not self.page_numbers:
            return None
        return self.page_numbers[max(bisect_right(self.page_starts, offset) - 1, 0)]


def build_source(request: ChunkRequest) -> Source:
    """Normalized text to chunk; pages are joined with a blank line and remembered by offset."""
    if request.pages is None:
        return Source(normalize_newlines(request.text or request.markdown or ""))
    parts: list[str] = []
    starts: list[int] = []
    numbers: list[int] = []
    cursor = 0
    for i, page in enumerate(request.pages):
        body = normalize_newlines(page.markdown or page.text or "")
        if parts:
            cursor += len(PAGE_SEPARATOR)
        starts.append(cursor)
        numbers.append(page.page if page.page is not None else i + 1)
        parts.append(body)
        cursor += len(body)
    text = PAGE_SEPARATOR.join(parts)
    if not text.strip():
        raise ValueError("no page has 'text' or 'markdown' to chunk")
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f"pages exceed {MAX_INPUT_CHARS} characters")
    return Source(text, starts, numbers)


def parse_params(strategy: str, params: dict[str, Any]) -> _Params:
    return STRATEGIES[strategy].params.model_validate(params)


SyncChunker = Callable[[str], list[Chunk]]


def sync_chunker(params: _Params) -> SyncChunker:
    if isinstance(params, FixedParams):
        return FixedSizeChunker(params.chars(params.size), params.chars(params.overlap)).chunk
    if isinstance(params, HierarchicalParams):
        return HierarchicalChunker(
            params.chars(params.max_size), params.chars(params.overlap)
        ).chunk
    if isinstance(params, SentenceParams):
        return SentenceChunker(params.chars(params.target_size), params.overlap_sentences).chunk
    if isinstance(params, MarkdownParams):
        return MarkdownHeadingChunker(params.chars(params.max_size)).chunk
    raise TypeError(f"no synchronous chunker for {type(params).__name__}")


async def run_chunking(
    request: ChunkRequest, params: _Params, embedder: Callable[[str], Embedder] | None = None
) -> ChunkResponse:
    started = time.perf_counter()
    source = build_source(request)
    if isinstance(params, SemanticParams):
        if embedder is None or not params.model:
            raise ValueError("semantic chunking needs params.model: an embedding deployment")
        chunks = await SemanticChunker(
            embedder(params.model), params.breakpoint_percentile, params.chars(params.max_size)
        ).chunk(source.text)
    else:
        chunks = sync_chunker(params)(source.text)
    out = [
        ChunkOut(
            id=f"chunk-{c.index + 1:04d}",
            text=c.text,
            start=c.start,
            end=c.end,
            page=source.page_of(c.start),
            heading_path=c.section_path or None,
            tokens_estimate=estimate_tokens(c.text),
        )
        for c in chunks
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000
    return ChunkResponse(
        chunks=out, stats=compute_stats(request.strategy, out, len(source.text), elapsed_ms)
    )


def histogram(sizes: list[int], buckets: int = HISTOGRAM_BUCKETS) -> list[HistogramBucket]:
    if not sizes:
        return []
    lo, hi = min(sizes), max(sizes)
    if lo == hi:
        return [HistogramBucket(lo=lo, hi=hi, count=len(sizes))]
    width = -(-(hi - lo + 1) // buckets)
    out = [
        HistogramBucket(lo=lo + i * width, hi=lo + (i + 1) * width - 1, count=0)
        for i in range(buckets)
    ]
    for size in sizes:
        out[min((size - lo) // width, buckets - 1)].count += 1
    while out and out[-1].count == 0:
        out.pop()
    return out


def compute_stats(
    strategy: str, chunks: list[ChunkOut], input_chars: int, elapsed_ms: float
) -> ChunkStats:
    sizes = [len(c.text) for c in chunks]
    return ChunkStats(
        strategy=strategy,
        count=len(chunks),
        input_chars=input_chars,
        total_chars=sum(sizes),
        min_chars=min(sizes, default=0),
        max_chars=max(sizes, default=0),
        mean_chars=round(statistics.fmean(sizes), 1) if sizes else 0.0,
        median_chars=float(statistics.median(sizes)) if sizes else 0.0,
        total_tokens_estimate=sum(c.tokens_estimate for c in chunks),
        histogram=histogram(sizes),
        elapsed_ms=round(elapsed_ms, 2),
    )
