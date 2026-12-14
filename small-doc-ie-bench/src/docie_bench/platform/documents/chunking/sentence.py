from __future__ import annotations

import re

from docie_bench.platform.documents.chunking.base import Chunk, Chunker, normalize_newlines
from docie_bench.platform.documents.chunking.fixed import FixedSizeChunker

# A sentence ends at terminal punctuation followed by whitespace, or at a blank line.
_BOUNDARY = re.compile(
    r"(?:(?<=[.!?。])|(?<=[.!?。][\"'”)\]]))\s+|\n[ \t]*\n\s*"
)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each sentence in ``text``, surrounding whitespace excluded."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _BOUNDARY.finditer(text):
        _append_trimmed(text, cursor, match.start(), spans)
        cursor = match.end()
    _append_trimmed(text, cursor, len(text), spans)
    return spans


def _append_trimmed(text: str, start: int, end: int, out: list[tuple[int, int]]) -> None:
    piece = text[start:end]
    stripped = piece.strip()
    if stripped:
        lead = len(piece) - len(piece.lstrip())
        out.append((start + lead, start + lead + len(stripped)))


class SentenceChunker(Chunker):
    """Packs whole sentences into chunks of at most ``target_chars``.

    ``overlap_sentences`` repeats the last sentences of a chunk at the start of
    the next. A single sentence longer than ``target_chars`` is split into
    fixed windows.
    """

    name = "sentence"

    def __init__(self, target_chars: int = 1000, overlap_sentences: int = 0) -> None:
        if target_chars <= 0:
            raise ValueError("target_chars must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.target_chars = target_chars
        self.overlap_sentences = overlap_sentences
        self.fallback = FixedSizeChunker(size=target_chars, overlap=0)

    def chunk(self, text: str) -> list[Chunk]:
        text = normalize_newlines(text)
        chunks = self.chunk_span(text, 0)
        for index, chunk in enumerate(chunks):
            chunk.index = index
        return chunks

    def chunk_span(
        self,
        text: str,
        offset: int,
        section_path: list[str] | None = None,
        level: int | None = None,
    ) -> list[Chunk]:
        """Chunk ``text`` that starts at ``offset`` in a larger document."""
        spans = sentence_spans(text)
        chunks: list[Chunk] = []
        path = list(section_path or [])

        def emit(start: int, end: int) -> None:
            chunks.append(
                Chunk(
                    text=text[start:end],
                    index=len(chunks),
                    start=offset + start,
                    end=offset + end,
                    section_path=list(path),
                    level=level,
                )
            )

        i = 0
        while i < len(spans):
            first_start, first_end = spans[i]
            if first_end - first_start > self.target_chars:
                for window in self.fallback.chunk_span(
                    text[first_start:first_end], offset + first_start, path, level
                ):
                    window.index = len(chunks)
                    chunks.append(window)
                i += 1
                continue
            j = i + 1
            while j < len(spans) and spans[j][1] - first_start <= self.target_chars:
                j += 1
            emit(first_start, spans[j - 1][1])
            if j >= len(spans):
                break
            i = max(j - self.overlap_sentences, i + 1)
            # Shrink the overlap until the next chunk can reach a new sentence.
            while i < j and spans[j][1] - spans[i][0] > self.target_chars:
                i += 1
        return chunks
