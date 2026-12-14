"""Chunkers: split parsed documents into retrieval-ready pieces with source offsets."""

from docie_bench.platform.documents.chunking.base import Chunk, Chunker, estimate_tokens
from docie_bench.platform.documents.chunking.fixed import FixedSizeChunker
from docie_bench.platform.documents.chunking.hierarchical import (
    HierarchicalChunker,
    Section,
    parse_sections,
)
from docie_bench.platform.documents.chunking.markdown import MarkdownHeadingChunker
from docie_bench.platform.documents.chunking.semantic import SemanticChunker
from docie_bench.platform.documents.chunking.sentence import SentenceChunker, sentence_spans

__all__ = [
    "Chunk",
    "Chunker",
    "FixedSizeChunker",
    "HierarchicalChunker",
    "MarkdownHeadingChunker",
    "Section",
    "SemanticChunker",
    "SentenceChunker",
    "estimate_tokens",
    "parse_sections",
    "sentence_spans",
]
