"""Turn texts, chunks or a document into vectors through a deployed embedding model.

Text goes to the deployment's OpenAI ``/embeddings`` in batches. Page images go
one per request in the chat-style multimodal form (``messages`` with an
``image_url`` part) that vLLM-class multimodal embedding servers accept.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import math
import time
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from docie_bench import chat_api
from docie_bench.agents.api import _client
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.openai_protocol import openai_error
from docie_bench.platform.documents.embedding_models import Modality, list_embed_models
from docie_bench.serving import recency
from docie_bench.serving.placement_resolver import STORE_PROFILE_PREFIX

TEXT_BATCH = 32
MAX_TEXTS = 1024
MAX_FILE_BYTES = 25 * 1024 * 1024
_TEXT_SUFFIXES = {".txt", ".md"}


class EmbedError(Exception):
    """Carries an OpenAI-shaped error (or 202 loading) response back to the route."""

    def __init__(self, response: JSONResponse) -> None:
        super().__init__("embedding failed")
        self.response = response


class ChunkIn(BaseModel):
    """One chunk as /v1/documents/chunk returns it; extra keys are ignored."""

    model_config = ConfigDict(extra="allow")

    text: str
    id: str | None = None
    chunk_id: str | None = None
    page: int | None = None
    page_start: int | None = None


class FileIn(BaseModel):
    filename: str
    content_b64: str


class EmbedRequest(BaseModel):
    model: str = Field(min_length=1)
    mode: Literal["auto", "text", "pages"] = "auto"
    texts: list[str] | None = None
    chunks: list[ChunkIn] | None = None
    file: FileIn | None = None
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0, le=2000)
    max_pages: int = Field(default=10, ge=1, le=50)
    return_vectors: bool = True

    @model_validator(mode="after")
    def _one_input(self) -> EmbedRequest:
        given = [x for x in (self.texts, self.chunks, self.file) if x]
        if len(given) != 1:
            raise ValueError("provide exactly one non-empty input: texts, chunks or file")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ItemSource(BaseModel):
    kind: Literal["text", "chunk", "page_image"]
    page: int | None = None
    chunk_id: str | None = None


class EmbedItem(BaseModel):
    id: str
    source: ItemSource
    text: str | None = None
    vector: list[float] | None = None
    multi_vector: list[list[float]] | None = None
    multi_vector_shape: list[int] | None = None
    norm: float


class EmbedResponse(BaseModel):
    model: str
    modality: Modality
    strategy: Literal["texts", "chunks", "parse_chunk", "page_images"]
    dimensions: int
    items: list[EmbedItem]
    latency_ms: int
    pages_total: int | None = None
    truncated: bool = False


def split_fixed(text: str, size: int, overlap: int) -> list[str]:
    """Fixed-size character windows with overlap, cut at whitespace when one is near."""
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def _decode(file: FileIn) -> bytes:
    try:
        raw = base64.b64decode(file.content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 content: {exc}") from exc
    if not raw:
        raise ValueError("file is empty")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB")
    return raw


def _with_temp(raw: bytes, suffix: str, fn: Any) -> Any:
    with NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(raw)
        tmp = Path(handle.name)
    try:
        return fn(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _page_count(path: Path) -> int | None:
    try:
        import pdf_inspector

        return int(pdf_inspector.classify_pdf(str(path)).page_count)
    except Exception:  # noqa: BLE001 - best effort; the rasterizer enforces the cap
        return None


def _tiff_frames(path: Path, max_pages: int) -> tuple[list[tuple[int, str]], int]:
    from PIL import Image, ImageSequence

    from docie_bench.vision import _image_to_png

    with Image.open(path) as image:
        total = int(getattr(image, "n_frames", 1))
        pages = []
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            if index >= max_pages:
                break
            pages.append((index + 1, _image_to_png(frame, page=index + 1).data_url()))
    return pages, total


def render_pages(
    raw: bytes, filename: str, max_pages: int
) -> tuple[list[tuple[int, str]], int]:
    """(page number, PNG data URL) for the first ``max_pages`` pages, and the page total."""
    from docie_bench.vision import load_document_images

    suffix = Path(filename).suffix.lower() or ".pdf"

    def _render(tmp: Path) -> tuple[list[tuple[int, str]], int]:
        pages = None
        if suffix in {".tif", ".tiff"}:
            return _tiff_frames(tmp, max_pages)
        count = _page_count(tmp) if suffix == ".pdf" else None
        if count:
            pages = list(range(1, min(count, max_pages) + 1))
        images = load_document_images(tmp, max_pages=max_pages, pages=pages)
        return [(img.page, img.data_url()) for img in images], count or len(images)

    result: tuple[list[tuple[int, str]], int] = _with_temp(raw, suffix, _render)
    return result


def parse_pages(raw: bytes, filename: str) -> list[tuple[int, str]]:
    """(page number, text) per page: pdf_text for PDFs, Tesseract for images."""
    from docie_bench.ocr.factory import get_ocr_backend

    suffix = Path(filename).suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        return [(1, raw.decode("utf-8", errors="replace"))]
    backend = "pdf_text" if suffix == ".pdf" else "tesseract"

    def _parse(tmp: Path) -> list[tuple[int, str]]:
        try:
            blocks = get_ocr_backend(backend).extract(tmp)
        except ImportError as exc:
            raise ValueError(
                f"{backend} is not installed on this server; pick an image or document "
                "embedding model to embed the page directly"
            ) from exc
        by_page: dict[int, list[str]] = defaultdict(list)
        for block in blocks:
            by_page[block.page].append(block.text)
        return [(page, "\n".join(by_page[page])) for page in sorted(by_page)]

    result: list[tuple[int, str]] = _with_temp(raw, suffix or ".pdf", _parse)
    return result


def _norm(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values))


async def _post(profile: ModelProfile, body: dict[str, Any], tokens: list[int]) -> dict[str, Any]:
    result = await chat_api._post_upstream(
        _client(),
        f"{profile.base_url}/embeddings",
        {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"},
        {**body, "model": profile.model},
        profile,
        error_hint=" (is this an embedding deployment?)",
    )
    if isinstance(result, JSONResponse):
        raise EmbedError(result)
    usage = result.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
        tokens.append(usage["prompt_tokens"])
    return result


def _vectors(payload: dict[str, Any], expected: int) -> list[Any]:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected:
        raise EmbedError(
            openai_error(
                f"upstream returned {len(data) if isinstance(data, list) else 0} embeddings "
                f"for {expected} inputs",
                status_code=502,
                error_type="upstream_error",
            )
        )
    ordered = sorted(data, key=lambda row: int(row.get("index", 0)))
    return [row.get("embedding") for row in ordered]


async def embed_texts(profile: ModelProfile, texts: list[str], tokens: list[int]) -> list[Any]:
    out: list[Any] = []
    for start in range(0, len(texts), TEXT_BATCH):
        batch = texts[start : start + TEXT_BATCH]
        payload = await _post(profile, {"input": batch, "encoding_format": "float"}, tokens)
        out.extend(_vectors(payload, len(batch)))
    return out


def image_embedding_body(data_url: str) -> dict[str, Any]:
    """The one place the page-image wire format lives."""
    return {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]}
        ],
        "encoding_format": "float",
    }


async def embed_images(
    profile: ModelProfile, data_urls: list[str], tokens: list[int]
) -> list[Any]:
    out: list[Any] = []
    for url in data_urls:
        out.extend(_vectors(await _post(profile, image_embedding_body(url), tokens), 1))
    return out


def _item(
    item_id: str, source: ItemSource, text: str | None, raw: Any, return_vectors: bool
) -> tuple[EmbedItem, int]:
    if not isinstance(raw, list) or not raw:
        raise EmbedError(
            openai_error(
                "upstream returned an empty embedding", status_code=502, error_type="upstream_error"
            )
        )
    preview = text[:280] if text else None
    if isinstance(raw[0], list):
        rows = [[float(v) for v in row] for row in raw]
        dims = len(rows[0])
        norm = sum(_norm(row) for row in rows) / len(rows)
        return (
            EmbedItem(
                id=item_id,
                source=source,
                text=preview,
                multi_vector=rows if return_vectors else None,
                multi_vector_shape=[len(rows), dims],
                norm=round(norm, 6),
            ),
            dims,
        )
    vector = [float(v) for v in raw]
    return (
        EmbedItem(
            id=item_id,
            source=source,
            text=preview,
            vector=vector if return_vectors else None,
            norm=round(_norm(vector), 6),
        ),
        len(vector),
    )


async def _resolve(model: str) -> ModelProfile:
    resolved = await chat_api._resolve_or_error(model)
    if isinstance(resolved, JSONResponse):
        raise EmbedError(resolved)
    return resolved


async def _modality_of(model: str) -> Modality:
    try:
        candidates = await list_embed_models()
    except Exception:  # noqa: BLE001 - unknown modality falls back to text
        return "text"
    bare = model.removeprefix(STORE_PROFILE_PREFIX)
    for candidate in candidates:
        if candidate.name == model:
            return candidate.modality
    for candidate in candidates:
        if bare in (candidate.name, candidate.store_name):
            return candidate.modality
    return "text"


async def run_embed(
    req: EmbedRequest, *, tenant_id: str, api_key_id: str | None = None
) -> EmbedResponse:
    """Embed the request's input; raises ``EmbedError`` or ``ValueError`` (a 400)."""
    started = time.perf_counter()
    modality = await _modality_of(req.model)
    profile = await _resolve(req.model)

    texts: list[str] = []
    sources: list[ItemSource] = []
    images: list[tuple[int, str]] = []
    strategy: Literal["texts", "chunks", "parse_chunk", "page_images"]
    pages_total: int | None = None

    if req.texts:
        strategy = "texts"
        if any(not t.strip() for t in req.texts):
            raise ValueError("texts must not contain blank entries")
        texts = list(req.texts)
        sources = [ItemSource(kind="text") for _ in texts]
    elif req.chunks:
        strategy = "chunks"
        kept = [c for c in req.chunks if c.text.strip()]
        texts = [c.text for c in kept]
        sources = [
            ItemSource(
                kind="chunk",
                chunk_id=c.chunk_id or c.id,
                page=c.page if c.page is not None else c.page_start,
            )
            for c in kept
        ]
    else:
        assert req.file is not None
        raw = _decode(req.file)
        use_pages = req.mode == "pages" or (
            req.mode == "auto" and modality in ("image", "document")
        )
        if use_pages:
            if modality == "text":
                raise ValueError(
                    f"{req.model} is a text embedding model; page images need an image or "
                    "document embedding model (or use mode 'text')"
                )
            strategy = "page_images"
            images, pages_total = await asyncio.to_thread(
                render_pages, raw, req.file.filename, req.max_pages
            )
        else:
            strategy = "parse_chunk"
            pages = await asyncio.to_thread(parse_pages, raw, req.file.filename)
            pages_total = len(pages)
            for page, page_text in pages:
                for index, piece in enumerate(
                    split_fixed(page_text, req.chunk_size, req.chunk_overlap)
                ):
                    texts.append(piece)
                    sources.append(
                        ItemSource(kind="chunk", page=page, chunk_id=f"p{page}-c{index + 1}")
                    )
    if not texts and not images:
        raise ValueError("no text to embed (the input was empty or the document has no text)")
    if len(texts) > MAX_TEXTS:
        raise ValueError(f"too many inputs ({len(texts)}); the limit is {MAX_TEXTS}")

    tokens: list[int] = []
    try:
        if images:
            raws = await embed_images(profile, [url for _, url in images], tokens)
            sources = [ItemSource(kind="page_image", page=page) for page, _ in images]
            texts_for_items: list[str | None] = [None] * len(images)
        else:
            raws = await embed_texts(profile, texts, tokens)
            texts_for_items = list(texts)
        items: list[EmbedItem] = []
        dims = 0
        for index, (source, text, vec) in enumerate(
            zip(sources, texts_for_items, raws, strict=True)
        ):
            item, dims = _item(f"item-{index + 1}", source, text, vec, req.return_vectors)
            items.append(item)
    except EmbedError as failure:
        chat_api._record_usage_outcome(
            profile.name, "embed", tenant_id, started, failure.response, api_key_id
        )
        raise
    outcome = {"usage": {"prompt_tokens": sum(tokens)}} if tokens else {}
    chat_api._record_usage_outcome(
        profile.name, "embed", tenant_id, started, outcome, api_key_id
    )
    recency.stamp_served_profile(profile.name)
    return EmbedResponse(
        model=req.model,
        modality=modality,
        strategy=strategy,
        dimensions=dims,
        items=items,
        latency_ms=int((time.perf_counter() - started) * 1000),
        pages_total=pages_total,
        truncated=bool(images) and pages_total is not None and pages_total > len(images),
    )

