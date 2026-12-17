"""Parse a document with one of the OCR backends and normalize the artifact.

The backends, cache and processor live in :mod:`docie_bench.ocr`; this module
only describes them as user-facing strategies and reshapes an ``OCRArtifact``
into pages, blocks, text and markdown.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from docie_bench.ocr.artifact import OCRArtifact, OCRQualitySignals
from docie_bench.ocr.factory import OCR_BACKENDS, get_ocr_backend
from docie_bench.ocr.service import OCRProcessor, processor_from_settings
from docie_bench.schemas.common import OCRBlock
from docie_bench.settings import get_settings

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
OutputFormat = Literal["text", "markdown", "blocks"]
ALL_FORMATS: tuple[OutputFormat, ...] = ("text", "markdown", "blocks")


class StrategyOutputs(BaseModel):
    text: bool = True
    layout: bool = Field(description="Blocks carry bounding boxes.")
    markdown: Literal["native", "derived", "none"]
    confidence: bool


class ParseStrategy(BaseModel):
    id: str
    label: str
    description: str
    engine: Literal["library", "served_model"]
    available: bool
    reason: str | None = None
    accepts: list[str]
    outputs: StrategyOutputs
    default: bool = False


class ParseBlock(BaseModel):
    id: str
    text: str
    bbox: list[float] | None = Field(default=None, description="[x0, y0, x1, y1]")
    kind: Literal["heading", "line", "list_item", "table_row", "table", "markup"]
    confidence: float | None = None


class ParsePage(BaseModel):
    page: int
    width: float | None = None
    height: float | None = None
    text: str | None = None
    markdown: str | None = None
    blocks: list[ParseBlock] = Field(default_factory=list)
    #: Audio only: where this segment sits in the recording, in seconds.
    start_s: float | None = None
    end_s: float | None = None


class ParseResponse(BaseModel):
    strategy: str
    backend_version: str
    page_count: int
    pages: list[ParsePage]
    text: str | None = None
    markdown: str | None = None
    latency_ms: int
    cache_hit: bool
    quality: OCRQualitySignals


class ParseError(Exception):
    """A parse request the caller can fix; ``status`` is the HTTP code to answer with."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


_META: dict[str, dict[str, Any]] = {
    "liteparse": {
        "label": "LiteParse (PDF text layer + OCR fallback)",
        "description": "Reads the PDF text layer with PDFium and OCRs scanned pages. "
        "Fast, keeps layout boxes; the default for PDFs.",
        "accepts": [".pdf", ".txt"],
        "outputs": StrategyOutputs(layout=True, markdown="derived", confidence=False),
    },
    "tesseract": {
        "label": "Tesseract OCR",
        "description": "Classic OCR for scanned images. Plain text lines, no layout.",
        "accepts": [*IMAGE_SUFFIXES, ".txt"],
        "outputs": StrategyOutputs(layout=False, markdown="derived", confidence=False),
    },
    "paddleocr": {
        "label": "PaddleOCR",
        "description": "Deep-learning OCR for images, with line boxes and confidences.",
        "accepts": [*IMAGE_SUFFIXES, ".txt"],
        "outputs": StrategyOutputs(layout=True, markdown="derived", confidence=True),
    },
    "xiaomi": {
        "label": "Xiaomi-OCR (served VLM)",
        "description": "A deployed vision model that transcribes each page to markdown.",
        "accepts": [".pdf", *IMAGE_SUFFIXES],
        "outputs": StrategyOutputs(layout=False, markdown="native", confidence=False),
    },
    "minicpm": {
        "label": "MiniCPM-OCR (served VLM)",
        "description": "A deployed vision model for text, tables, formulas, seals and charts.",
        "accepts": [".pdf", *IMAGE_SUFFIXES],
        "outputs": StrategyOutputs(layout=False, markdown="derived", confidence=False),
    },
}

_SERVED = frozenset({"xiaomi", "minicpm"})
_INSTALL_HINT = {"tesseract": "[ocr]", "paddleocr": "[paddle]"}


def _canonical(strategy: str) -> str:
    normalized = strategy.lower().strip()
    for name, aliases, _module in OCR_BACKENDS:
        if normalized == name or normalized in aliases:
            return name
    raise ParseError(
        422,
        f"Unknown strategy {strategy!r}. Expected one of: "
        + ", ".join(name for name, _a, _m in OCR_BACKENDS),
    )


def _unavailable_reason(name: str, module: str | None) -> str | None:
    if name in _SERVED:
        try:
            get_ocr_backend(name)._profile()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - the message is the answer
            return str(exc) or "No live deployment for this model."
        return None
    if module is not None and importlib.util.find_spec(module) is None:
        extra = _INSTALL_HINT.get(name, "")
        return (
            f"Python package '{module}' is not installed "
            f"(pip install small-doc-ie-bench{extra})."
        )
    if name == "tesseract" and shutil.which("tesseract") is None:
        return "The tesseract binary is not on PATH."
    return None


def list_strategies() -> list[ParseStrategy]:
    default = _default_strategy()
    strategies = []
    for name, _aliases, module in OCR_BACKENDS:
        meta = _META.get(name)
        if meta is None:
            continue
        reason = _unavailable_reason(name, module)
        strategies.append(
            ParseStrategy(
                id=name,
                engine="served_model" if name in _SERVED else "library",
                available=reason is None,
                reason=reason,
                default=name == default,
                **meta,
            )
        )
    return strategies


def _default_strategy() -> str:
    try:
        return _canonical(get_settings().default_ocr_backend)
    except ParseError:
        return "liteparse"


MAX_PAGES = 10_000


def parse_page_range(spec: str | None) -> set[int] | None:
    """``"1-3,5"`` to ``{1, 2, 3, 5}``; empty means every page."""
    if spec is None or not spec.strip():
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not match:
            raise ParseError(422, f"Invalid page range {part!r}; use e.g. 1-3,5")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start:
            raise ParseError(422, f"Invalid page range {part!r}; use e.g. 1-3,5")
        if len(pages) + end - start >= MAX_PAGES:
            raise ParseError(422, f"Page selection is too large; at most {MAX_PAGES} pages")
        pages.update(range(start, end + 1))
    return pages


def _processor() -> OCRProcessor:
    return processor_from_settings(get_settings())


def parse_document(
    path: Path,
    *,
    strategy: str,
    pages: set[int] | None = None,
    language: str | None = None,
    formats: tuple[OutputFormat, ...] = ALL_FORMATS,
) -> ParseResponse:
    name = _canonical(strategy)
    accepts = _META[name]["accepts"]
    suffix = path.suffix.lower()
    if suffix not in accepts:
        raise ParseError(
            415, f"Strategy {name!r} does not read {suffix} files; it accepts {', '.join(accepts)}."
        )
    started = time.perf_counter()
    try:
        result = _processor().process(path, backend_name=name, language=language)
    except RuntimeError as exc:
        raise ParseError(503, str(exc)) from exc
    except ValueError as exc:
        raise ParseError(422, str(exc)) from exc
    response = normalize_artifact(
        result.artifact,
        strategy=name,
        sizes=page_sizes(path),
        pages=pages,
        formats=formats,
        latency_ms=0,
        cache_hit=result.cache_hit,
    )
    response.latency_ms = int((time.perf_counter() - started) * 1000)
    return response


def page_sizes(path: Path) -> dict[int, tuple[float, float]]:
    """Page width/height in the coordinate space the layout backends use.

    PDFs report PDF points (liteparse's space, top-left origin); images report
    pixels. Best-effort: an unreadable file yields no sizes, never an error.
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            from liteparse import LiteParse

            parsed = LiteParse(ocr_enabled=False, quiet=True).parse(path)
            return {p.page_num: (float(p.width), float(p.height)) for p in parsed.pages}
        if suffix in IMAGE_SUFFIXES:
            from PIL import Image

            with Image.open(path) as image:
                return {1: (float(image.width), float(image.height))}
    except Exception:  # noqa: BLE001 - sizes are decoration, not the result
        return {}
    return {}


def normalize_artifact(
    artifact: OCRArtifact,
    *,
    strategy: str,
    sizes: dict[int, tuple[float, float]],
    pages: set[int] | None,
    formats: tuple[OutputFormat, ...],
    latency_ms: int,
    cache_hit: bool,
) -> ParseResponse:
    by_page: dict[int, list[OCRBlock]] = {}
    for block in artifact.blocks:
        by_page.setdefault(block.page, []).append(block)
    all_pages = sorted(set(sizes) | set(by_page))
    selected = [p for p in all_pages if pages is None or p in pages]
    markdown_mode = _META[strategy]["outputs"].markdown

    out_pages: list[ParsePage] = []
    for number in selected:
        blocks = by_page.get(number, [])
        width, height = sizes.get(number, (None, None))
        text = "\n".join(block.text for block in blocks)
        out_pages.append(
            ParsePage(
                page=number,
                width=width,
                height=height,
                text=text if "text" in formats else None,
                markdown=(
                    _page_markdown(blocks, native=markdown_mode == "native")
                    if "markdown" in formats and markdown_mode != "none"
                    else None
                ),
                blocks=[_block(block) for block in blocks] if "blocks" in formats else [],
            )
        )
    return ParseResponse(
        strategy=strategy,
        backend_version=artifact.backend_version,
        page_count=len(all_pages),
        pages=out_pages,
        text=(
            "\n\n".join(page.text or "" for page in out_pages) if "text" in formats else None
        ),
        markdown=(
            "\n\n".join(page.markdown or "" for page in out_pages).strip()
            if "markdown" in formats and markdown_mode != "none"
            else None
        ),
        latency_ms=latency_ms,
        cache_hit=cache_hit,
        quality=artifact.quality,
    )


def _block(block: OCRBlock) -> ParseBlock:
    bbox = block.bbox
    return ParseBlock(
        id=block.id,
        text=block.text,
        bbox=[bbox.x0, bbox.y0, bbox.x1, bbox.y1] if bbox is not None else None,
        kind=_kind(block.text),
        confidence=block.confidence,
    )


def _kind(
    text: str,
) -> Literal["heading", "line", "list_item", "table_row", "table", "markup"]:
    stripped = text.lstrip()
    if stripped.startswith("<table") or stripped.startswith("<html"):
        return "table"
    if stripped.startswith("$$") or stripped.startswith("\\["):
        return "markup"
    if re.match(r"#{1,6}\s", stripped):
        return "heading"
    if stripped.startswith("|") and stripped.rstrip().endswith("|"):
        return "table_row"
    if re.match(r"([-*+•]|\d+[.)])\s", stripped):
        return "list_item"
    return "line"


def _page_markdown(blocks: list[OCRBlock], *, native: bool) -> str:
    """The page as markdown: the model's own when it writes markdown, else from layout.

    Derived markdown keeps reading order, starts a paragraph at a vertical gap
    larger than a line, and promotes a line noticeably taller than body text
    to a heading.
    """
    boxed = [block for block in blocks if block.bbox is not None]
    if native or not blocks or len(boxed) != len(blocks):
        return "\n".join(block.text for block in blocks)
    heights = [b.bbox.y1 - b.bbox.y0 for b in boxed]  # type: ignore[union-attr]
    body = statistics.median(heights) or 1.0
    parts: list[str] = []
    previous: OCRBlock | None = None
    previous_heading = False
    for block, height in zip(boxed, heights, strict=True):
        text = block.text
        is_heading = height >= 1.35 * body and len(text) <= 120 and not text.startswith("#")
        if is_heading:
            text = f"## {text}"
        if previous is None:
            parts.append(text)
        else:
            gap = block.bbox.y0 - previous.bbox.y1  # type: ignore[union-attr]
            new_paragraph = is_heading or previous_heading or gap > 0.8 * body or gap < -body
            parts.append(("\n\n" if new_paragraph else "\n") + text)
        previous = block
        previous_heading = is_heading
    return "".join(parts)
