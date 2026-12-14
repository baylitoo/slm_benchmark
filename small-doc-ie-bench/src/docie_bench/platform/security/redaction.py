"""PDF redaction: PII detection on positioned words, then true redaction.

Words and their boxes come from liteparse (PDFium text layer; scanned pages
are OCR'd with word boxes). Each page's words are joined into one string, the
PII analyzers run on it, and every detected character span is mapped back to
the words it overlaps, merged into one box per line.

Burning removes the content under each box. With PyMuPDF importable the PDF
is redacted in place (text, vector art and image pixels under the box are
deleted, the rest of the text layer stays selectable). Without it every page
is rasterized, the boxes are painted, and the PDF is rebuilt from the images:
nothing survives under a box, but the output has no text layer.
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from docie_bench.agents.guard import guard_analyze, labels_from_entities
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security.detection import REGEX_TYPES, detect_regex
from docie_bench.schemas.common import BoundingBox
from docie_bench.settings import get_settings

BoxSource = Literal["regex", "model", "term", "manual"]
BurnMethod = Literal["redact", "rasterize"]

CUSTOM_TYPE = "CUSTOM"
BOX_PADDING = 1.0
RASTER_DPI = 150


class RedactionBox(BaseModel):
    """One region to black out, in PDF points (top-left origin, as displayed)."""

    id: str
    page: int
    type: str
    source: BoxSource = "manual"
    bbox: BoundingBox


@dataclass(frozen=True)
class Word:
    text: str
    line: int
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class PageWords:
    page: int
    width: float
    height: float
    words: list[Word] = field(default_factory=list)
    ocr: bool = False
    text: str = ""
    # char offset span of each word inside ``text``
    offsets: list[tuple[int, int]] = field(default_factory=list)

    def build_text(self) -> None:
        pieces: list[str] = []
        cursor = 0
        previous_line: int | None = None
        self.offsets = []
        for word in self.words:
            if previous_line is not None:
                sep = " " if word.line == previous_line else "\n"
                pieces.append(sep)
                cursor += 1
            self.offsets.append((cursor, cursor + len(word.text)))
            pieces.append(word.text)
            cursor += len(word.text)
            previous_line = word.line
        self.text = "".join(pieces)


@dataclass(frozen=True)
class Span:
    type: str
    source: BoxSource
    start: int
    end: int


def read_pages(pdf: bytes, *, ocr: bool = True) -> list[PageWords]:
    """Positioned words per page (text layer, OCR for pages without one)."""
    from liteparse import LiteParse

    settings = get_settings()
    parser = LiteParse(
        ocr_enabled=ocr,
        ocr_server_url=settings.ocr_server_url,
        ocr_language=settings.ocr_language,
        dpi=float(settings.ocr_dpi),
        emit_word_boxes=True,
        quiet=True,
    )
    result = parser.parse(pdf)
    pages: list[PageWords] = []
    for page in result.pages:
        current = PageWords(
            page=int(page.page_num), width=float(page.width), height=float(page.height)
        )
        for line, item in enumerate(page.text_items):
            current.words.extend(_item_words(item, line))
            if getattr(item, "font_name", None) in (None, "", "OCR"):
                current.ocr = True
        if current.ocr:
            # OCR returns one item per word: rebuild lines from geometry so
            # multi-token values (phone, IBAN) read as one line.
            current.words = _group_lines(current.words)
        current.build_text()
        pages.append(current)
    return pages


def _item_words(item: object, line: int) -> list[Word]:
    boxes = list(getattr(item, "words", None) or [])
    if boxes:
        return [
            Word(
                text=str(w.text),
                line=line,
                x0=float(w.x),
                y0=float(w.y),
                x1=float(w.x) + float(w.width),
                y1=float(w.y) + float(w.height),
            )
            for w in boxes
            if str(w.text).strip()
        ]
    # OCR items can come without word boxes: split the item box by characters.
    text = str(getattr(item, "text", "") or "")
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not tokens:
        return []
    x = float(getattr(item, "x", 0.0))
    y = float(getattr(item, "y", 0.0))
    width = float(getattr(item, "width", 0.0))
    height = float(getattr(item, "height", 0.0))
    per_char = width / max(len(text), 1)
    return [
        Word(
            text=token,
            line=line,
            x0=x + start * per_char,
            y0=y,
            x1=x + end * per_char,
            y1=y + height,
        )
        for token, start, end in tokens
    ]


def _group_lines(words: list[Word]) -> list[Word]:
    """Words whose vertical centre falls in a line's band join that line."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.y0 + w.y1) / 2):
        centre = (word.y0 + word.y1) / 2
        if lines and lines[-1][0].y0 <= centre <= lines[-1][0].y1:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [
        replace(word, line=index)
        for index, line in enumerate(lines)
        for word in sorted(line, key=lambda w: w.x0)
    ]


def term_spans(text: str, terms: list[str]) -> list[Span]:
    """Case-insensitive whole-word matches of each term (any whitespace between tokens)."""
    spans: list[Span] = []
    for term in terms:
        tokens = term.split()
        if not tokens:
            continue
        pattern = re.compile(
            r"(?<!\w)" + r"\s+".join(re.escape(t) for t in tokens) + r"(?!\w)", re.IGNORECASE
        )
        spans.extend(Span(CUSTOM_TYPE, "term", m.start(), m.end()) for m in pattern.finditer(text))
    return spans


def boxes_for_spans(page: PageWords, spans: list[Span]) -> list[RedactionBox]:
    """Map character spans to word boxes: one box per span per line."""
    boxes: list[RedactionBox] = []
    for span in _dedupe(spans):
        by_line: dict[int, list[Word]] = {}
        for word, (start, end) in zip(page.words, page.offsets, strict=True):
            if start < span.end and span.start < end:
                by_line.setdefault(word.line, []).append(word)
        for words in by_line.values():
            boxes.append(
                RedactionBox(
                    id=f"p{page.page}-{len(boxes) + 1}",
                    page=page.page,
                    type=span.type,
                    source=span.source,
                    bbox=BoundingBox(
                        x0=max(0.0, min(w.x0 for w in words) - BOX_PADDING),
                        y0=max(0.0, min(w.y0 for w in words) - BOX_PADDING),
                        x1=min(page.width, max(w.x1 for w in words) + BOX_PADDING),
                        y1=min(page.height, max(w.y1 for w in words) + BOX_PADDING),
                    ),
                )
            )
    return boxes


def _dedupe(spans: list[Span]) -> list[Span]:
    """Drop spans fully inside an earlier-kept one (input order = priority);
    partial overlaps are kept so no detected character loses its box."""
    kept: list[Span] = []
    for span in spans:
        if any(k.start <= span.start and span.end <= k.end for k in kept):
            continue
        kept.append(span)
    return sorted(kept, key=lambda s: s.start)


async def detect(
    pages: list[PageWords],
    *,
    entity_types: list[str] | None,
    use_regex: bool,
    guard: ModelProfile | None,
    http_client: httpx.AsyncClient | None,
    terms: list[str],
    guard_threshold: float | None = None,
) -> list[RedactionBox]:
    """All boxes to redact. Guard errors propagate (fail closed)."""
    regex_types = [t for t in REGEX_TYPES if entity_types is None or t in entity_types]
    boxes: list[RedactionBox] = []
    for page in pages:
        if not page.text:
            continue
        spans = term_spans(page.text, terms)
        if use_regex and regex_types:
            spans.extend(
                Span(s.type, "regex", s.start, s.end) for s in detect_regex(page.text, regex_types)
            )
        if guard is not None and http_client is not None:
            result = await guard_analyze(
                page.text,
                guard=guard,
                http_client=http_client,
                labels=labels_from_entities(entity_types),
                threshold=guard_threshold,
            )
            spans.extend(Span(e.type, "model", e.start, e.end) for e in result.entities)
        boxes.extend(boxes_for_spans(page, spans))
    return boxes


def pymupdf_available() -> bool:
    return importlib.util.find_spec("pymupdf") is not None


def burn(
    pdf: bytes, boxes: list[RedactionBox], *, method: BurnMethod | None = None
) -> tuple[bytes, BurnMethod]:
    """Redact ``boxes`` out of ``pdf``; returns the new PDF and the method used."""
    chosen: BurnMethod = method or ("redact" if pymupdf_available() else "rasterize")
    if chosen == "redact":
        out = _burn_vector(pdf, boxes)
        if out is not None:
            return out, chosen
    return _burn_raster(pdf, boxes), "rasterize"


def _burn_vector(pdf: bytes, boxes: list[RedactionBox]) -> bytes | None:
    """In-place redaction; ``None`` when a boxed page is rotated (the text
    reader cannot see rotated text, so the result could not be verified)."""
    # Optional dependency, typed as Any: not declared in pyproject.
    pymupdf: Any = importlib.import_module("pymupdf")
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        by_page: dict[int, list[RedactionBox]] = {}
        for box in boxes:
            by_page.setdefault(box.page, []).append(box)
        if any(doc[n - 1].rotation for n in by_page if 1 <= n <= doc.page_count):
            return None
        for number, page_boxes in by_page.items():
            if not 1 <= number <= doc.page_count:
                continue
            page = doc[number - 1]
            for box in page_boxes:
                rect = pymupdf.Rect(box.bbox.x0, box.bbox.y0, box.bbox.x1, box.bbox.y1)
                page.add_redact_annot(rect, fill=(0, 0, 0))
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
        doc.set_metadata({})
        doc.del_xml_metadata()
        return bytes(doc.tobytes(garbage=4, deflate=True))
    finally:
        doc.close()


def _burn_raster(pdf: bytes, boxes: list[RedactionBox], *, dpi: int = RASTER_DPI) -> bytes:
    from liteparse import LiteParse
    from PIL import Image, ImageDraw

    # screenshot() takes a path, not bytes.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.pdf"
        path.write_bytes(pdf)
        shots = LiteParse(dpi=float(dpi), quiet=True).screenshot(path)
    shots = sorted(shots, key=lambda s: s.page_num)
    if not shots:
        raise ValueError("PDF contains no pages")
    scale = dpi / 72.0
    images: list[Image.Image] = []
    for shot in shots:
        image = Image.open(io.BytesIO(shot.image_bytes)).convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in boxes:
            if box.page == shot.page_num:
                draw.rectangle(
                    (
                        box.bbox.x0 * scale,
                        box.bbox.y0 * scale,
                        box.bbox.x1 * scale,
                        box.bbox.y1 * scale,
                    ),
                    fill=(0, 0, 0),
                )
        images.append(image)
    out = io.BytesIO()
    images[0].save(
        out, format="PDF", save_all=True, append_images=images[1:], resolution=float(dpi)
    )
    return out.getvalue()


def unread_text_pages(pdf: bytes, pages: list[PageWords]) -> list[int]:
    """Pages with a text layer the word reader could not place (e.g. rotated
    pages): their text was only OCR'd, or not read at all."""
    import pdf_inspector

    with_text = {
        int(item.page)
        for item in pdf_inspector.extract_text_with_positions_bytes(pdf)
        if item.item_type == "text" and str(item.text).strip()
    }
    read = {p.page for p in pages if p.words and not p.ocr}
    return sorted(with_text - read)


def residual_words(redacted: bytes, boxes: list[RedactionBox]) -> int:
    """Text-layer words of the output whose centre still sits under a box."""
    count = 0
    for page in read_pages(redacted, ocr=False):
        page_boxes = [b.bbox for b in boxes if b.page == page.page]
        for word in page.words:
            cx, cy = (word.x0 + word.x1) / 2, (word.y0 + word.y1) / 2
            if any(b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1 for b in page_boxes):
                count += 1
    return count


class PageReport(BaseModel):
    page: int
    count: int
    by_type: dict[str, int]
    regions: list[dict[str, object]]


class RedactionReport(BaseModel):
    """What was (or would be) redacted. Never carries the redacted values."""

    total: int
    by_type: dict[str, int]
    pages: list[PageReport]
    method: BurnMethod | None = None
    residual_words: int | None = None


def build_report(
    boxes: list[RedactionBox],
    *,
    method: BurnMethod | None = None,
    residual: int | None = None,
) -> RedactionReport:
    pages: list[PageReport] = []
    for number in sorted({b.page for b in boxes}):
        page_boxes = [b for b in boxes if b.page == number]
        pages.append(
            PageReport(
                page=number,
                count=len(page_boxes),
                by_type=dict(Counter(b.type for b in page_boxes)),
                regions=[
                    {"type": b.type, "source": b.source, "bbox": b.bbox.model_dump()}
                    for b in page_boxes
                ],
            )
        )
    return RedactionReport(
        total=len(boxes),
        by_type=dict(Counter(b.type for b in boxes)),
        pages=pages,
        method=method,
        residual_words=residual,
    )
