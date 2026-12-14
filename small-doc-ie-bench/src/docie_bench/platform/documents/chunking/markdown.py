from __future__ import annotations

from docie_bench.platform.documents.chunking.base import Chunk, Chunker, normalize_newlines
from docie_bench.platform.documents.chunking.hierarchical import Section, parse_sections
from docie_bench.platform.documents.chunking.sentence import SentenceChunker


class MarkdownHeadingChunker(Chunker):
    """One chunk per heading: the heading and its own text, up to the next heading.

    Unlike ``hierarchical`` it never merges a subtree, so every chunk maps to
    exactly one heading path. A section over ``max_chars`` is sentence-packed.
    """

    name = "markdown"

    def __init__(self, max_chars: int = 2000) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars
        self.fallback = SentenceChunker(target_chars=max_chars)

    def chunk(self, text: str) -> list[Chunk]:
        text = normalize_newlines(text)
        chunks: list[Chunk] = []
        self._emit(parse_sections(text), text, [], chunks)
        for index, chunk in enumerate(chunks):
            chunk.index = index
        return chunks

    def _emit(self, section: Section, text: str, path: list[str], out: list[Chunk]) -> None:
        if section.level > 0:
            path = [*path, section.title or ""]
        start, end = section.start, section.own_end
        own = text[start:end]
        if own.strip():
            lead = len(own) - len(own.lstrip())
            start, end = start + lead, start + lead + len(own.strip())
            if end - start <= self.max_chars:
                out.append(
                    Chunk(
                        text=text[start:end],
                        index=len(out),
                        start=start,
                        end=end,
                        section_path=path,
                        level=section.level,
                    )
                )
            else:
                out.extend(self.fallback.chunk_span(text[start:end], start, path, section.level))
        for child in section.children:
            self._emit(child, text, path, out)
