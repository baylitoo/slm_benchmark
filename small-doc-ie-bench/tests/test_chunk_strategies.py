from __future__ import annotations

import asyncio

import pytest

from docie_bench.platform.documents.chunking import (
    MarkdownHeadingChunker,
    SemanticChunker,
    SentenceChunker,
    sentence_spans,
)
from docie_bench.platform.documents.chunking.service import (
    ChunkRequest,
    PageInput,
    build_source,
    histogram,
    parse_params,
    sync_chunker,
)

TEXT = (
    "Invoice INV-2041 was issued on 3 March. It is payable within 30 days. "
    "The seller is ACME GmbH!\n\n"
    "Late payments accrue 2% interest per month? Yes. Contact billing for disputes."
)


def test_sentence_spans_are_exact_source_slices() -> None:
    spans = sentence_spans(TEXT)

    assert [TEXT[s:e] for s, e in spans] == [
        "Invoice INV-2041 was issued on 3 March.",
        "It is payable within 30 days.",
        "The seller is ACME GmbH!",
        "Late payments accrue 2% interest per month?",
        "Yes.",
        "Contact billing for disputes.",
    ]


def test_sentence_spans_keep_closing_brackets_and_quotes() -> None:
    text = 'Terms apply (see Annex A.) Payment is due. He said "pay now!" Then left.'

    assert [text[s:e] for s, e in sentence_spans(text)] == [
        "Terms apply (see Annex A.)",
        "Payment is due.",
        'He said "pay now!"',
        "Then left.",
    ]


def test_sentence_packing_respects_target_and_never_cuts_a_sentence() -> None:
    chunks = SentenceChunker(target_chars=80).chunk(TEXT)

    assert [c.text for c in chunks] == [
        "Invoice INV-2041 was issued on 3 March. It is payable within 30 days.",
        "The seller is ACME GmbH!\n\nLate payments accrue 2% interest per month? Yes.",
        "Contact billing for disputes.",
    ]
    assert all(TEXT[c.start : c.end] == c.text and len(c.text) <= 80 for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]


def test_sentence_overlap_repeats_the_last_sentence() -> None:
    chunks = SentenceChunker(target_chars=80, overlap_sentences=1).chunk(TEXT)

    assert chunks[1].text.startswith("It is payable within 30 days.")
    assert chunks[-1].text.endswith("Contact billing for disputes.")
    assert all(TEXT[c.start : c.end] == c.text for c in chunks)


MD = """Cover note.

# Contract

Parties agree.

## Payment

Pay in 30 days.

## Termination

Either party may terminate.
"""


def test_markdown_emits_one_chunk_per_heading_with_its_path() -> None:
    chunks = MarkdownHeadingChunker(max_chars=500).chunk(MD)

    assert [(c.section_path, c.text) for c in chunks] == [
        ([], "Cover note."),
        (["Contract"], "# Contract\n\nParties agree."),
        (["Contract", "Payment"], "## Payment\n\nPay in 30 days."),
        (["Contract", "Termination"], "## Termination\n\nEither party may terminate."),
    ]
    assert all(MD[c.start : c.end] == c.text for c in chunks)


def test_markdown_sentence_packs_an_oversized_section() -> None:
    doc = "# Terms\n\n" + " ".join(f"Clause {i} applies." for i in range(20))
    chunks = MarkdownHeadingChunker(max_chars=60).chunk(doc)

    assert len(chunks) > 1
    assert all(c.section_path == ["Terms"] and len(c.text) <= 60 for c in chunks)
    assert all(doc[c.start : c.end] == c.text for c in chunks)


def _topic_embedder(calls: list[list[str]]):  # type: ignore[no-untyped-def]
    async def embed(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[1.0, 0.0] if "pay" in t.lower() else [0.0, 1.0] for t in texts]

    return embed


def test_semantic_splits_where_the_topic_changes() -> None:
    text = "Pay within 30 days. Payment is by wire. The office is in Lyon. Visitors sign in."
    calls: list[list[str]] = []
    chunker = SemanticChunker(_topic_embedder(calls), breakpoint_percentile=50, max_chars=500)

    chunks = asyncio.run(chunker.chunk(text))

    assert [c.text for c in chunks] == [
        "Pay within 30 days. Payment is by wire.",
        "The office is in Lyon. Visitors sign in.",
    ]
    assert len(calls) == 1
    assert len(calls[0]) == 4
    assert all(text[c.start : c.end] == c.text for c in chunks)


def test_semantic_caps_chunk_size_even_without_a_topic_shift() -> None:
    text = " ".join(f"Pay item {i} now." for i in range(10))
    chunker = SemanticChunker(_topic_embedder([]), breakpoint_percentile=90, max_chars=40)

    chunks = asyncio.run(chunker.chunk(text))

    assert len(chunks) > 1
    assert all(len(c.text) <= 40 for c in chunks)


def test_token_unit_scales_sizes_by_four_chars() -> None:
    params = parse_params("fixed", {"size": 5, "overlap": 0, "unit": "tokens"})

    chunks = sync_chunker(params)("x" * 45)

    assert [len(c.text) for c in chunks] == [20, 20, 5]


def test_fixed_params_reject_overlap_not_below_size() -> None:
    with pytest.raises(ValueError, match="overlap must be smaller"):
        parse_params("fixed", {"size": 10, "overlap": 10})


def test_pages_join_and_map_offsets_back_to_page_numbers() -> None:
    request = ChunkRequest(
        pages=[PageInput(page=3, text="First page."), PageInput(markdown="# Second\n\nBody.")],
        strategy="sentence",
    )
    source = build_source(request)

    assert source.text == "First page.\n\n# Second\n\nBody."
    assert source.page_of(0) == 3
    assert source.page_of(source.text.index("# Second")) == 2


def test_histogram_buckets_cover_every_chunk() -> None:
    buckets = histogram([10, 12, 50, 90, 100])

    assert sum(b.count for b in buckets) == 5
    assert buckets[0].lo == 10
    assert buckets[-1].hi >= 100


def test_fixed_and_hierarchical_reject_overlap_that_amplifies_the_output() -> None:
    text = "x" * 2_000_000
    for params in (
        {"size": 200_000, "overlap": 199_999},
        {"max_size": 200_000, "overlap": 199_999},
    ):
        strategy = "fixed" if "size" in params else "hierarchical"
        with pytest.raises(ValueError, match="would copy more than"):
            sync_chunker(parse_params(strategy, params))(text)


def test_heading_offsets_ignore_form_feeds_inside_a_line() -> None:
    from docie_bench.platform.documents.chunking.hierarchical import parse_sections

    text = "Preamble.\fcontinued\n# Terms\nBody."
    (terms,) = parse_sections(text).children
    assert terms.start == text.index("# Terms")
    assert terms.content == "Body."
