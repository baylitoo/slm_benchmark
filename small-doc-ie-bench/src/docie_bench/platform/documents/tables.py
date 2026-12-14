"""Table detection and extraction from documents.

Three strategies produce the same normalized shape:

* ``geometry``: the PDF text layer (liteparse word boxes), clustered into rows
  by y and columns by x-gaps. No model, no OCR; text PDFs only.
* ``ocr_layout``: the same clustering over boxes from an OCR backend that
  returns geometry (PaddleOCR, or liteparse with OCR for scanned PDFs).
* ``vlm``: a deployed vision OCR model asked for the page's tables as markup
  (markdown or HTML), parsed back into rows.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Strategy = Literal["geometry", "ocr_layout", "vlm"]
STRATEGIES: tuple[Strategy, ...] = ("geometry", "ocr_layout", "vlm")
OCR_LAYOUT_BACKENDS = ("paddleocr", "liteparse")

#: Gap between two boxes on one line, in line heights, above which they are
#: separate cells rather than words of one cell.
CELL_GAP_FACTOR = 0.9
#: Vertical gap, in line heights, that ends a table: between two multi-cell
#: rows (tables are often airy), and next to a single-cell (wrapped) line.
ROW_BREAK_FACTOR = 3.0
WRAP_BREAK_FACTOR = 1.6
#: Median words per cell above which a region is two columns of prose.
PROSE_WORDS_PER_CELL = 5


class TableError(ValueError):
    """A request the chosen strategy cannot serve (bad input, nothing usable)."""


class ExtractedTable(BaseModel):
    page: int
    pages: list[int] = Field(default_factory=list)
    bbox: list[float] | None = None
    header: list[str]
    rows: list[list[str]]
    confidence: float
    strategy: Strategy


class StrategyInfo(BaseModel):
    name: Strategy
    available: bool
    description: str
    detail: str | None = None
    options: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Box:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 0.1)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class _Segment:
    x0: float
    x1: float
    y0: float
    y1: float
    text: str


# ---------------------------------------------------------------------------
# Geometry clustering (shared by geometry and ocr_layout)
# ---------------------------------------------------------------------------


def detect_tables(
    boxes: Iterable[Box],
    *,
    strategy: Strategy = "geometry",
    min_rows: int = 2,
    min_cols: int = 2,
) -> list[ExtractedTable]:
    """Find tables in positioned text: runs of aligned multi-cell lines."""
    by_page: dict[int, list[Box]] = {}
    for box in boxes:
        if box.text.strip():
            by_page.setdefault(box.page, []).append(box)
    tables: list[ExtractedTable] = []
    for page in sorted(by_page):
        page_boxes = by_page[page]
        unit = statistics.median(b.height for b in page_boxes)
        lines = [_segments(line, unit) for line in _lines(page_boxes, unit)]
        for region in _regions(lines, unit, min_rows=min_rows):
            table = _table_from_region(region, page=page, strategy=strategy)
            if table is not None and len(table.header) >= min_cols:
                tables.append(table)
    return tables


def _lines(boxes: list[Box], unit: float) -> list[list[Box]]:
    lines: list[list[Box]] = []
    centers: list[float] = []
    for box in sorted(boxes, key=lambda b: (b.cy, b.x0)):
        if lines and abs(box.cy - centers[-1]) <= unit * 0.5:
            lines[-1].append(box)
            centers[-1] = statistics.fmean(b.cy for b in lines[-1])
        else:
            lines.append([box])
            centers.append(box.cy)
    return lines


def _segments(line: list[Box], unit: float) -> list[_Segment]:
    segments: list[_Segment] = []
    for box in sorted(line, key=lambda b: b.x0):
        last = segments[-1] if segments else None
        if last is not None and box.x0 - last.x1 <= unit * CELL_GAP_FACTOR:
            last.text = f"{last.text} {box.text.strip()}"
            last.x1 = max(last.x1, box.x1)
            last.y0 = min(last.y0, box.y0)
            last.y1 = max(last.y1, box.y1)
        else:
            segments.append(_Segment(box.x0, box.x1, box.y0, box.y1, box.text.strip()))
    return segments


def _regions(
    lines: list[list[_Segment]], unit: float, *, min_rows: int
) -> list[list[list[_Segment]]]:
    """Group consecutive multi-cell lines into table regions.

    A single-cell line between two multi-cell lines (a wrapped cell) stays in
    the region; a large vertical gap or a run of single-cell lines ends it.
    """
    regions: list[list[list[_Segment]]] = []
    current: list[list[_Segment]] = []
    pending: list[_Segment] | None = None

    def close() -> None:
        nonlocal current
        if sum(1 for line in current if len(line) >= 2) >= min_rows:
            regions.append(current)
        current = []

    for line in lines:
        previous = pending or (current[-1] if current else None)
        limit = ROW_BREAK_FACTOR if len(line) >= 2 and pending is None else WRAP_BREAK_FACTOR
        if previous is not None and line[0].y0 - max(s.y1 for s in previous) > unit * limit:
            close()
            pending = None
        if len(line) >= 2:
            if pending is not None and current:
                current.append(pending)
            pending = None
            current.append(line)
        elif current and pending is None:
            pending = line
        else:
            pending = None
            close()
    close()
    return regions


def _table_from_region(
    region: list[list[_Segment]], *, page: int, strategy: Strategy
) -> ExtractedTable | None:
    anchors = _column_anchors(region)
    if len(anchors) < 2:
        return None
    grid: list[list[str]] = []
    aligned = total = 0
    for line in region:
        cells = [""] * len(anchors)
        for seg in line:
            col, overlaps = _assign(seg, anchors)
            total += 1
            aligned += int(overlaps)
            cells[col] = f"{cells[col]} {seg.text}".strip()
        filled = [c for c in cells if c]
        if len(filled) == 1 and grid:
            idx = next(i for i, c in enumerate(cells) if c)
            grid[-1][idx] = f"{grid[-1][idx]} {cells[idx]}".strip()
            continue
        grid.append(cells)
    if len(grid) < 2:
        return None
    words = [len(c.split()) for row in grid for c in row if c]
    if statistics.median(words) > PROSE_WORDS_PER_CELL:
        return None
    width = len(anchors)
    fill = statistics.fmean(sum(1 for c in row if c) / width for row in grid)
    confidence = round(fill * (aligned / total if total else 0.0), 2)
    segs = [s for line in region for s in line]
    bbox = [
        round(min(s.x0 for s in segs), 1),
        round(min(s.y0 for s in segs), 1),
        round(max(s.x1 for s in segs), 1),
        round(max(s.y1 for s in segs), 1),
    ]
    return ExtractedTable(
        page=page,
        pages=[page],
        bbox=bbox,
        header=grid[0],
        rows=grid[1:],
        confidence=confidence,
        strategy=strategy,
    )


def _column_anchors(region: list[list[_Segment]]) -> list[tuple[float, float]]:
    """Column x-ranges from the rows with the most cells.

    The fullest rows define the columns, so a cell spanning two columns in a
    sparser row cannot fuse them.
    """
    widest = max(len(line) for line in region)
    full = [line for line in region if len(line) == widest]
    if len(full) < 2:
        full = [line for line in region if len(line) >= max(2, widest - 1)]
    spans = sorted((seg.x0, seg.x1) for line in full for seg in line)
    anchors: list[list[float]] = []
    for x0, x1 in spans:
        if anchors and x0 <= anchors[-1][1]:
            anchors[-1][1] = max(anchors[-1][1], x1)
        else:
            anchors.append([x0, x1])
    return [(a[0], a[1]) for a in anchors]


def _assign(seg: _Segment, anchors: list[tuple[float, float]]) -> tuple[int, bool]:
    best, best_overlap = 0, 0.0
    for idx, (x0, x1) in enumerate(anchors):
        overlap = min(seg.x1, x1) - max(seg.x0, x0)
        if overlap > best_overlap:
            best, best_overlap = idx, overlap
    if best_overlap > 0:
        return best, True
    center = (seg.x0 + seg.x1) / 2
    nearest = min(
        range(len(anchors)),
        key=lambda i: min(abs(center - anchors[i][0]), abs(center - anchors[i][1])),
    )
    return nearest, False


# ---------------------------------------------------------------------------
# Markup parsing (vlm strategy)
# ---------------------------------------------------------------------------

_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_pipe_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells = re.split(r"(?<!\\)\|", body)
    return [cell.strip().replace("\\|", "|") for cell in cells]


def parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Pipe tables (header row, separator row, body rows) found in ``text``."""
    lines = text.splitlines()
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _SEPARATOR.match(lines[i + 1]):
            header = _split_pipe_row(lines[i])
            rows: list[list[str]] = []
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_fit(_split_pipe_row(lines[i]), len(header)))
                i += 1
            tables.append((header, rows))
        else:
            i += 1
    return tables


class _HTMLTables(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._depth = 0
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._span = 1
        self._rowspan = 1
        # column -> rows still covered by a rowspan cell from an earlier row
        self._reserved: dict[int, int] = {}

    def _take_reserved(self, col: int) -> None:
        if self._row is None:
            return
        self._row.extend([""] * (col - len(self._row)) + [""])
        self._reserved[col] -= 1
        if not self._reserved[col]:
            del self._reserved[col]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._depth += 1
            if self._depth == 1:
                self.tables.append([])
                self._reserved = {}
        elif self._depth == 1 and tag == "tr":
            self._row = []
        elif self._depth == 1 and tag in ("td", "th") and self._row is not None:
            self._cell = []
            values = dict(attrs)
            span = values.get("colspan") or "1"
            self._span = int(span) if span.isdigit() else 1
            rowspan = values.get("rowspan") or "1"
            self._rowspan = int(rowspan) if rowspan.isdigit() else 1
            while len(self._row) in self._reserved:
                self._take_reserved(len(self._row))
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = " ".join("".join(self._cell).split())
            start = len(self._row)
            self._row.extend([text] + [""] * (max(self._span, 1) - 1))
            if self._rowspan > 1:
                for col in range(start, len(self._row)):
                    self._reserved[col] = self._rowspan - 1
            self._cell = None
        elif tag == "tr" and self._row is not None:
            for col in sorted(self._reserved):
                if col >= len(self._row):
                    self._take_reserved(col)
            if self._row and self.tables:
                self.tables[-1].append(self._row)
            self._row = None
        elif tag == "table" and self._depth:
            self._depth -= 1

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_html_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    parser = _HTMLTables()
    parser.feed(text)
    parser.close()
    out: list[tuple[list[str], list[list[str]]]] = []
    for grid in parser.tables:
        if not grid:
            continue
        width = max(len(row) for row in grid)
        out.append((_fit(grid[0], width), [_fit(row, width) for row in grid[1:]]))
    return out


def _fit(row: list[str], width: int) -> list[str]:
    return (row + [""] * width)[:width]


def tables_from_markup(text: str, *, page: int) -> list[ExtractedTable]:
    parsed = parse_html_tables(text) if "<table" in text.lower() else []
    parsed += parse_markdown_tables(text)
    tables: list[ExtractedTable] = []
    for header, rows in parsed:
        if not rows and not any(header):
            continue
        consistent = sum(1 for r in rows if sum(1 for c in r if c) >= len(header) / 2)
        confidence = round(0.9 * (consistent / len(rows) if rows else 0.5), 2)
        tables.append(
            ExtractedTable(
                page=page,
                pages=[page],
                header=header,
                rows=rows,
                confidence=confidence,
                strategy="vlm",
            )
        )
    return tables


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

_GROUP = "[   ]"
_FR_NUMBER = re.compile(
    rf"^(?:\d{{1,3}}(?:{_GROUP}\d{{3}})+(?:,\d+)?"  # 1 234 or 1 234,56
    r"|\d{1,3}(?:\.\d{3})+,\d+"  # 1.234,56
    r"|\d+,\d+"  # 12,5
    r"|\d+(?:\.\d+)?)$"  # 1234 / 1234.5 (already canonical)
)
_CURRENCY = re.compile(r"^(?:€|\$|£|EUR|USD|GBP)\s*|\s*(?:€|\$|£|EUR|USD|GBP)$")


def normalize_number(value: str) -> str | None:
    """Canonical ``1234.56`` for a French-formatted number, else ``None``.

    Thousands separators (space, NBSP, narrow NBSP, dot before a decimal comma)
    are dropped and the decimal comma becomes a dot. Currency marks are dropped,
    a percent sign is kept. Dates, codes with leading zeros and text are left
    alone (``None``).
    """
    text = value.strip()
    if not text:
        return None
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    text = _CURRENCY.sub("", text).strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1].strip()
    if text[:1] in ("-", "+", "−"):
        negative, text = text[:1] != "+", text[1:].strip()
    if not _FR_NUMBER.match(text):
        return None
    if "," in text:
        canonical = re.sub(_GROUP, "", text.replace(".", "")).replace(",", ".")
    else:
        canonical = re.sub(_GROUP, "", text)
    if len(canonical) > 1 and canonical.startswith("0") and canonical.isdigit():
        return None
    if negative:
        canonical = f"-{canonical}"
    return f"{canonical}%" if percent else canonical


def normalize_numbers(table: ExtractedTable) -> ExtractedTable:
    rows = [[normalize_number(cell) or cell for cell in row] for row in table.rows]
    return table.model_copy(update={"rows": rows})


def merge_continued(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    """Join a table with the next one when it continues on the next page under
    the same header (the repeated header row is dropped)."""
    merged: list[ExtractedTable] = []
    for table in tables:
        last = merged[-1] if merged else None
        if (
            last is not None
            and table.page == (last.pages or [last.page])[-1] + 1
            and _same_header(last.header, table.header)
        ):
            merged[-1] = last.model_copy(
                update={
                    "rows": last.rows + table.rows,
                    "pages": [*(last.pages or [last.page]), table.page],
                    "confidence": round(min(last.confidence, table.confidence), 2),
                }
            )
        else:
            merged.append(table)
    return merged


def _same_header(a: Sequence[str], b: Sequence[str]) -> bool:
    def norm(cells: Sequence[str]) -> list[str]:
        return [" ".join(c.lower().split()) for c in cells]

    return len(a) == len(b) and norm(a) == norm(b) and any(a)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def to_csv(table: ExtractedTable) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(table.header)
    writer.writerows(table.rows)
    return buffer.getvalue()


def to_markdown(table: ExtractedTable) -> str:
    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    lines = [row(table.header), "| " + " | ".join("---" for _ in table.header) + " |"]
    lines += [row(r) for r in table.rows]
    return "\n".join(lines) + "\n"


def render(tables: list[ExtractedTable], fmt: Literal["csv", "markdown"]) -> str:
    if fmt == "csv":
        return "\n".join(to_csv(t) for t in tables)
    return "\n".join(
        f"### Table {i} (page {'-'.join(str(p) for p in (t.pages or [t.page]))})\n\n"
        + to_markdown(t)
        for i, t in enumerate(tables, start=1)
    )


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------


def parse_pages(spec: str | None) -> list[int] | None:
    """``"1,3-5"`` to ``[1, 3, 4, 5]``; empty means every page."""
    if not spec or not spec.strip():
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not match:
            raise TableError(f"Invalid page range {part!r}; use e.g. 1,3-5")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start or end - start > 1000:
            raise TableError(f"Invalid page range {part!r}")
        pages.update(range(start, end + 1))
    return sorted(pages)


def liteparse_boxes(path: Path, *, pages: list[int] | None, ocr: bool) -> list[Box]:
    """Word boxes from liteparse (top-left origin, PDF points)."""
    from liteparse import LiteParse, ParseError

    parser = LiteParse(
        ocr_enabled=ocr,
        quiet=True,
        emit_word_boxes=True,
        target_pages=",".join(str(p) for p in pages) if pages else None,
    )
    try:
        result = parser.parse(path)
    except ParseError as exc:
        raise TableError(f"Could not read the PDF: {exc}") from exc
    boxes: list[Box] = []
    for page in result.pages:
        for item in page.text_items:
            words = item.words or []
            parts: list[Any] = list(words) if words else [item]
            for part in parts:
                text = (part.text or "").strip()
                if text:
                    x0, y0 = float(part.x), float(part.y)
                    x1, y1 = x0 + float(part.width), y0 + float(part.height)
                    boxes.append(Box(page.page_num, x0, y0, x1, y1, text))
    return boxes


def ocr_backend_boxes(path: Path, *, backend: str, pages: list[int] | None) -> list[Box]:
    if backend == "liteparse":
        if path.suffix.lower() != ".pdf":
            raise TableError("ocr_layout with liteparse reads PDFs only; use paddleocr for images")
        return liteparse_boxes(path, pages=pages, ocr=True)
    from docie_bench.ocr.factory import get_ocr_backend

    blocks = get_ocr_backend(backend).extract(path)
    boxes = [
        Box(b.page, b.bbox.x0, b.bbox.y0, b.bbox.x1, b.bbox.y1, b.text)
        for b in blocks
        if b.bbox is not None and (pages is None or b.page in pages)
    ]
    if blocks and not boxes:
        raise TableError(f"OCR backend {backend!r} returned no box geometry")
    return boxes


def vlm_tables(path: Path, *, model: str | None, pages: list[int] | None) -> list[ExtractedTable]:
    from docie_bench.platform.documents.table_vlm import TableVLMBackend

    return TableVLMBackend(model=model).page_tables(path, pages=pages)


def extract_tables(
    path: Path,
    *,
    strategy: Strategy,
    pages: list[int] | None = None,
    ocr_backend: str | None = None,
    model: str | None = None,
    merge_pages: bool = True,
    numbers: bool = False,
) -> list[ExtractedTable]:
    suffix = path.suffix.lower()
    if strategy == "geometry":
        if suffix != ".pdf":
            raise TableError("geometry reads a PDF text layer; use ocr_layout or vlm for images")
        tables = detect_tables(liteparse_boxes(path, pages=pages, ocr=False), strategy=strategy)
    elif strategy == "ocr_layout":
        backend = ocr_backend or default_ocr_layout_backend()
        if backend not in OCR_LAYOUT_BACKENDS:
            raise TableError(
                f"ocr_layout needs a backend with box geometry: {', '.join(OCR_LAYOUT_BACKENDS)}"
            )
        boxes = ocr_backend_boxes(path, backend=backend, pages=pages)
        tables = detect_tables(boxes, strategy=strategy)
    else:
        tables = vlm_tables(path, model=model, pages=pages)
    if merge_pages:
        tables = merge_continued(tables)
    if numbers:
        tables = [normalize_numbers(t) for t in tables]
    return tables


def default_ocr_layout_backend() -> str:
    return "paddleocr" if importlib.util.find_spec("paddleocr") is not None else "liteparse"


def available_strategies() -> list[StrategyInfo]:
    """What each strategy needs and whether this deployment has it. Never raises."""
    from docie_bench.settings import get_settings

    paddle = importlib.util.find_spec("paddleocr") is not None
    vlm_model = get_settings().ocr_minicpm_model
    vlm_ok, vlm_detail = True, None
    try:
        from docie_bench.platform.documents.table_vlm import TableVLMBackend

        TableVLMBackend(model=vlm_model).resolve()
    except Exception as exc:  # noqa: BLE001 - unavailable is the answer
        vlm_ok, vlm_detail = False, str(exc)
    return [
        StrategyInfo(
            name="geometry",
            available=True,
            description="Text-layer PDFs: rows by position, columns by gaps. Fast, no model.",
        ),
        StrategyInfo(
            name="ocr_layout",
            available=True,
            description="Scans and images: OCR boxes clustered into rows and columns.",
            detail=None if paddle else "PaddleOCR not installed; scanned PDFs only (liteparse OCR)",
            options=["paddleocr", "liteparse"] if paddle else ["liteparse"],
        ),
        StrategyInfo(
            name="vlm",
            available=vlm_ok,
            description="A deployed vision OCR model reads the tables. Best on complex layouts.",
            detail=vlm_detail,
            options=[vlm_model],
        ),
    ]
