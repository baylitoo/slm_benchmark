"""Parse -> chunk -> embed pipeline behind small protocols, plus serving adapters.

Defaults run on what the platform already has (liteparse PDF text, a
fixed-size splitter, the /v1/embeddings + /v1/rerank + /v1/chat/completions
serving path). The platform parse/chunk/embed modules slot in behind the
same protocols.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fastapi.responses import JSONResponse

from docie_bench.platform.documents import collections_store as store

logger = logging.getLogger(__name__)

EMBED_BATCH = 32
# A cold embedding deployment answers 202 while it loads; indexing waits for it.
LOAD_RETRY_SECONDS = 10.0
LOAD_RETRY_ATTEMPTS = 30


@dataclass(frozen=True)
class PageText:
    page: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    page: int
    text: str
    start: int


class ServingError(RuntimeError):
    """A deployment could not answer (not found, loading, upstream error)."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class Parser(Protocol):
    def parse(self, path: Path) -> list[PageText]: ...


class Chunker(Protocol):
    def split(self, pages: list[PageText], *, size: int, overlap: int) -> list[TextChunk]: ...


class Embedder(Protocol):
    async def embed(self, model: str, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    async def rerank(self, model: str, query: str, documents: list[str]) -> list[float]: ...


class ChatModel(Protocol):
    async def complete(self, model: str, messages: list[dict[str, str]]) -> str: ...


class PdfTextParser:
    """PDF text layer (OCR for scanned pages) via the pdf_text backend; .txt/.md read as-is."""

    def parse(self, path: Path) -> list[PageText]:
        if path.suffix.lower() in {".txt", ".md"}:
            return [PageText(1, path.read_text(encoding="utf-8", errors="replace"))]
        from docie_bench.ocr.pdf_text import PdfTextBackend

        lines: dict[int, list[str]] = defaultdict(list)
        for block in PdfTextBackend().extract(path):
            lines[block.page].append(block.text)
        return [PageText(page, "\n".join(lines[page])) for page in sorted(lines)]


class FixedSizeChunker:
    """Character windows per page, cut on whitespace, with overlap."""

    def split(self, pages: list[PageText], *, size: int, overlap: int) -> list[TextChunk]:
        size = max(size, 100)
        overlap = min(max(overlap, 0), size // 2)
        chunks: list[TextChunk] = []
        for page in pages:
            text = " ".join(page.text.split())
            start = 0
            while start < len(text):
                end = min(start + size, len(text))
                if end < len(text):
                    cut = text.rfind(" ", start + size // 2, end)
                    end = cut if cut > start else end
                piece = text[start:end].strip()
                if piece:
                    chunks.append(TextChunk(page.page, piece, start))
                if end >= len(text):
                    break
                start = max(end - overlap, start + 1)
        return chunks


async def _resolve(model: str) -> Any:
    from docie_bench.chat_api import _resolve_or_error

    resolved = await _resolve_or_error(model)
    if isinstance(resolved, JSONResponse):
        raise ServingError(_error_message(resolved, model), resolved.status_code)
    return resolved


def _error_message(response: JSONResponse, model: str) -> str:
    import json

    try:
        body = json.loads(bytes(response.body))
    except ValueError:
        return f"{model}: HTTP {response.status_code}"
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if body.get("message"):
            return str(body["message"])
    return f"{model}: HTTP {response.status_code}"


@dataclass(frozen=True)
class Caller:
    """Who the usage ledger attributes serving calls to."""

    tenant_id: str = "anonymous"
    api_key_id: str | None = None


async def _post(
    model: str,
    path: str,
    payload: dict[str, Any],
    surface: str,
    caller: Caller,
    *,
    chat: bool = False,
) -> dict[str, Any]:
    from docie_bench.agents.api import _client
    from docie_bench.chat_api import _post_upstream, _record_usage_outcome
    from docie_bench.serving import recency

    profile = await _resolve(model)
    if chat and profile.kind != "passthrough":
        raise ServingError(f"{model!r} is a {profile.kind!r} profile, not a chat model", 400)
    body = {**payload, "model": profile.model}
    headers = {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"}
    started = time.perf_counter()
    result = await _post_upstream(_client(), f"{profile.base_url}{path}", headers, body, profile)
    _record_usage_outcome(
        profile.name, surface, caller.tenant_id, started, result, caller.api_key_id
    )
    if isinstance(result, JSONResponse):
        raise ServingError(_error_message(result, model), result.status_code)
    recency.stamp_served_profile(profile.name)
    return result


class ServingEmbedder:
    def __init__(self, caller: Caller | None = None) -> None:
        self.caller = caller or Caller()

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            result = await _post(model, "/embeddings", {"input": batch}, "embed", self.caller)
            data = sorted(result.get("data") or [], key=lambda item: item.get("index", 0))
            if len(data) != len(batch):
                raise ServingError(f"{model} returned {len(data)} vectors for {len(batch)} inputs")
            vectors.extend([list(map(float, item["embedding"])) for item in data])
        return vectors


class ServingReranker:
    def __init__(self, caller: Caller | None = None) -> None:
        self.caller = caller or Caller()

    async def rerank(self, model: str, query: str, documents: list[str]) -> list[float]:
        result = await _post(
            model, "/rerank", {"query": query, "documents": documents}, "rerank", self.caller
        )
        scores = [0.0] * len(documents)
        for item in result.get("results") or []:
            index = item.get("index")
            if isinstance(index, int) and 0 <= index < len(documents):
                scores[index] = float(item.get("relevance_score", 0.0))
        return scores


class ServingChat:
    def __init__(self, caller: Caller | None = None) -> None:
        self.caller = caller or Caller()

    async def complete(self, model: str, messages: list[dict[str, str]]) -> str:
        from docie_bench.llm.mojibake import fix_completion_content
        from docie_bench.settings import get_settings

        result = await _post(
            model,
            "/chat/completions",
            {
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 700,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "chat",
            self.caller,
            chat=True,
        )
        if get_settings().fix_mojibake:
            result = fix_completion_content(result)
        choices = result.get("choices") or []
        if not choices:
            raise ServingError(f"{model} returned no choices")
        return str((choices[0].get("message") or {}).get("content") or "")


@dataclass
class SearchServices:
    parser: Parser
    chunker: Chunker
    embedder: Embedder
    reranker: Reranker
    chat: ChatModel


def default_services(caller: Caller | None = None) -> SearchServices:
    return SearchServices(
        parser=PdfTextParser(),
        chunker=FixedSizeChunker(),
        embedder=ServingEmbedder(caller),
        reranker=ServingReranker(caller),
        chat=ServingChat(caller),
    )


async def _embed_waiting_for_load(
    embedder: Embedder, model: str, texts: list[str]
) -> list[list[float]]:
    for attempt in range(LOAD_RETRY_ATTEMPTS):
        try:
            return await embedder.embed(model, texts)
        except ServingError as exc:
            if exc.status_code != 202 or attempt == LOAD_RETRY_ATTEMPTS - 1:
                raise
            await asyncio.sleep(LOAD_RETRY_SECONDS)
    raise ServingError(f"{model} did not finish loading")


async def index_document(
    services: SearchServices,
    *,
    document_id: int,
    path: Path,
    embedding_model: str | None,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Parse, chunk, embed and store one uploaded document; failures land on the row."""
    try:
        pages = await asyncio.to_thread(services.parser.parse, path)
        chunks = services.chunker.split(pages, size=chunk_size, overlap=chunk_overlap)
        if not chunks:
            raise ValueError("no text could be extracted from this document")
        vectors: list[list[float]] | list[None] = [None] * len(chunks)
        if embedding_model:
            vectors = await _embed_waiting_for_load(
                services.embedder, embedding_model, [c.text for c in chunks]
            )
        await asyncio.to_thread(
            store.store_chunks,
            document_id,
            len(pages),
            [
                store.NewChunk(page=c.page, text=c.text, metadata={"start": c.start}, vector=v)
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
    except Exception as exc:  # noqa: BLE001 -- every failure is reported on the document
        logger.warning("indexing document %s failed: %s", document_id, exc)
        store.mark_document_failed(document_id, str(exc) or type(exc).__name__)
    finally:
        path.unlink(missing_ok=True)
