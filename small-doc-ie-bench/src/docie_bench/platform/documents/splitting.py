"""Split a PDF bundle into documents from page-level labels + first-page signals.

Boundary rules, strongest first:

1. A page counter saying ``2/3`` ("Page 2 of 3", "Page 2 sur 3") continues the
   current document, even if its label flickers.
2. A page counter saying ``1/n`` starts a new document.
3. A document that announced ``n`` pages ends after its n-th page.
4. The page's label changes (with enough confidence).
5. Same label, but a title line ("INVOICE", "Bon de commande") appears on a page
   whose predecessor had none: a new document of the same type.

Pages with no text never start a document; they join the one before.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from docie_bench.platform.documents.classification import (
    PRESETS,
    LabelScore,
    LabelSpec,
    is_other,
    normalize,
)

MIN_CONFIDENCE = 0.5

_COUNTER = re.compile(r"\bp(?:age|g|\.)?\s*(\d{1,3})\s*(?:/|of|sur|de)\s*(\d{1,3})\b")
_BARE_COUNTER = re.compile(r"^\s*(?:-\s*)?(\d{1,3})\s*/\s*(\d{1,3})\s*(?:-\s*)?$")
_PAGE_ONLY = re.compile(r"^\s*(?:page|p\.)\s*(\d{1,3})\s*$")


@dataclass(frozen=True)
class PageMarker:
    number: int
    total: int | None


def _edge_lines(text: str, count: int = 3) -> list[str]:
    lines = [line.strip() for line in normalize(text).splitlines() if line.strip()]
    return lines[:count] + lines[-count:] if len(lines) > 2 * count else lines


def page_marker(text: str) -> PageMarker | None:
    """A "page k of n" counter in the page's header or footer lines.

    Only edge lines are read, and a bare ``k/n`` must be the whole line, so a
    date like ``01/12/2026`` or a ratio in a table never counts.
    """
    for line in _edge_lines(text):
        match = _COUNTER.search(line)
        if match is None:
            match = _BARE_COUNTER.match(line)
        if match is not None:
            number, total = int(match.group(1)), int(match.group(2))
            if 1 <= number <= total:
                return PageMarker(number, total)
            continue
        only = _PAGE_ONLY.match(line)
        if only is not None:
            return PageMarker(int(only.group(1)), None)
    return None


def _title_words(labels: Sequence[LabelSpec]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for spec in labels:
        if is_other(spec.name):
            continue
        preset = PRESETS.get(normalize(spec.name))
        words = [spec.name, *(preset.keywords[:3] if preset else ())]
        out.extend((normalize(word), spec.name) for word in words)
    return out


def title_label(text: str, labels: Sequence[LabelSpec]) -> str | None:
    """The label named by a short title line near the top of the page."""
    lines = [line.strip() for line in normalize(text).splitlines() if line.strip()][:5]
    titles = _title_words(labels)
    for line in lines:
        if len(line) > 40:
            continue
        for word, label in titles:
            if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", line):
                return label
    return None


class PageEvidence(BaseModel):
    page: int
    text: str
    scores: list[LabelScore] | None = None

    @property
    def top(self) -> LabelScore | None:
        return self.scores[0] if self.scores else None


class Segment(BaseModel):
    start_page: int
    end_page: int
    label: str
    confidence: float
    reasons: list[str]


@dataclass
class _Open:
    pages: list[PageEvidence]
    reason: str
    expected_pages: int | None = None
    last_had_title: bool = False


def split_segments(
    pages: Sequence[PageEvidence],
    labels: Sequence[LabelSpec],
    *,
    min_confidence: float = MIN_CONFIDENCE,
) -> list[Segment]:
    """Group consecutive pages into documents (see the module docstring)."""
    closed: list[_Open] = []
    current: _Open | None = None
    for page in pages:
        has_text = bool(page.text.strip())
        marker = page_marker(page.text) if has_text else None
        title = title_label(page.text, labels) if has_text else None
        top = page.top
        reason: str | None = None
        if current is None:
            reason = "first page"
        elif not has_text or marker is not None and marker.number > 1:
            reason = None
        elif marker is not None and marker.number == 1:
            reason = "page counter restarts at 1"
        elif current.expected_pages is not None and len(current.pages) >= current.expected_pages:
            reason = f"previous document announced {current.expected_pages} page(s)"
        elif (
            top is not None
            and top.score >= min_confidence
            and not is_other(top.label)
            and top.label != _segment_label(current.pages)[0]
        ):
            reason = f"type changes to {top.label}"
        elif title is not None and not current.last_had_title:
            reason = f"new {title} title page"

        if reason is not None:
            if current is not None:
                closed.append(current)
            current = _Open(pages=[], reason=reason)
            if marker is not None and marker.number == 1 and marker.total:
                current.expected_pages = marker.total
        assert current is not None
        current.pages.append(page)
        if has_text:
            current.last_had_title = title is not None
    if current is not None:
        closed.append(current)
    return [_to_segment(seg) for seg in closed]


def _segment_label(pages: Sequence[PageEvidence]) -> tuple[str, float]:
    """Score-weighted vote over the pages' scores; confidence = mean score."""
    totals: dict[str, float] = {}
    scored = [p for p in pages if p.scores]
    for page in scored:
        for item in page.scores or []:
            totals[item.label] = totals.get(item.label, 0.0) + item.score
    if not totals:
        return "", 0.0
    label = max(totals, key=lambda name: totals[name])
    return label, totals[label] / len(scored)


def _to_segment(seg: _Open) -> Segment:
    label, confidence = _segment_label(seg.pages)
    return Segment(
        start_page=seg.pages[0].page,
        end_page=seg.pages[-1].page,
        label=label or "other",
        confidence=round(confidence, 4),
        reasons=[seg.reason],
    )


class PdfWriterUnavailableError(RuntimeError):
    """No PDF library able to write pages is installed."""


def split_pdf(data: bytes, segments: Sequence[Segment]) -> list[bytes]:
    """One PDF per segment, pages copied as-is (no re-rendering)."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise PdfWriterUnavailableError(
            "split download needs pypdfium2 on the server; segments are still returned"
        ) from exc
    source = pdfium.PdfDocument(data)
    try:
        out: list[bytes] = []
        for seg in segments:
            target = pdfium.PdfDocument.new()
            target.import_pages(source, list(range(seg.start_page - 1, seg.end_page)))
            buffer = io.BytesIO()
            target.save(buffer)
            target.close()
            out.append(buffer.getvalue())
        return out
    finally:
        source.close()
