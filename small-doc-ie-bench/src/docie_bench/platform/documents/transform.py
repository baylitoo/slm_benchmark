"""Summarize and translate engines: context-aware chunking over one chat seam.

The engines never talk HTTP themselves; they call a ``Chat`` function the
route builds from a resolved deployment, so tests drive them with a fake.
Budgets follow ``doc_summarization``'s ~3 chars/token convention and size
each call from the deployment's own ``context_length``.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

CHARS_PER_TOKEN = 3
DEFAULT_CONTEXT_TOKENS = 4096
PROMPT_OVERHEAD_TOKENS = 400
MIN_CHUNK_CHARS = 600
MAX_CALLS = 48

SummaryStyle = Literal["brief", "executive", "bullet", "structured"]
SummaryLength = Literal["short", "medium", "long"]

PARSED_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".html", ".htm", ".xml", ".rst", ".log",
}

LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "ar": "Arabic", "zh": "Chinese", "ja": "Japanese",
    "pl": "Polish", "ro": "Romanian", "tr": "Turkish", "ru": "Russian",
}


class TransformError(Exception):
    """A request the engines refuse, with the HTTP status the route returns."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ChatReply:
    text: str
    truncated: bool = False


Chat = Callable[[list[dict[str, str]], int], Awaitable[ChatReply]]


@dataclass
class CallLog:
    """Counts calls across one request and caps them (synchronous route)."""

    calls: int = 0
    warnings: list[str] = field(default_factory=list)

    async def ask(self, chat: Chat, messages: list[dict[str, str]], max_tokens: int) -> str:
        if self.calls >= MAX_CALLS:
            raise TransformError(
                f"document needs more than {MAX_CALLS} model calls; split it or use a model "
                "with a larger context",
                status_code=413,
            )
        self.calls += 1
        reply = await chat(messages, max_tokens)
        if reply.truncated:
            self.warnings.append(
                f"call {self.calls} hit max_tokens ({max_tokens}); its output may be cut short"
            )
        return reply.text.strip()


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.lower(), code)


def input_budget_chars(context_length: int | None, output_tokens: int) -> int:
    ctx = context_length or DEFAULT_CONTEXT_TOKENS
    return max(MIN_CHUNK_CHARS, (ctx - output_tokens - PROMPT_OVERHEAD_TOKENS) * CHARS_PER_TOKEN)


# -- text extraction -------------------------------------------------------


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _ocr_text(path: Path) -> str:
    from docie_bench.ocr.factory import get_ocr_backend

    blocks = get_ocr_backend("liteparse").extract(path)
    pages: dict[int, list[str]] = {}
    for block in blocks:
        pages.setdefault(block.page, []).append(block.text)
    return "\n\n".join("\n".join(pages[p]) for p in sorted(pages))


async def document_text(filename: str, data: bytes) -> str:
    """Plain text of an uploaded file: text formats decoded, others parsed."""
    suffix = Path(filename or "").suffix.lower()
    if suffix in TEXT_SUFFIXES or not suffix:
        return _decode(data)
    if suffix not in PARSED_SUFFIXES:
        raise TransformError(
            f"unsupported file type {suffix!r}: upload a PDF or a text file", status_code=415
        )
    with tempfile.TemporaryDirectory(prefix="docie-transform-") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            text = await asyncio.to_thread(_ocr_text, path)
        except Exception as exc:  # noqa: BLE001 - any parser failure is a 422 for the caller
            raise TransformError(f"could not read {filename!r}: {exc}") from exc
    if not text.strip():
        raise TransformError(f"no text could be extracted from {filename!r}")
    return text


# -- block splitting (paragraphs, fenced code kept whole) ---------------------


@dataclass
class Segment:
    text: str
    sep: str  # what followed it in the source, reproduced verbatim on reassembly


@dataclass
class Layout:
    lead: str
    segments: list[Segment]
    tail: str


def split_blocks(text: str) -> Layout:
    """Paragraph blocks with their exact separators; a ``` fence never splits."""
    lines = text.split("\n")
    lead_blank: list[str] = []
    i = 0
    while i < len(lines) and not lines[i].strip():
        lead_blank.append(lines[i])
        i += 1
    segments: list[Segment] = []
    current: list[str] = []
    blanks: list[str] = []
    in_fence = False
    for line in lines[i:]:
        if not line.strip() and not in_fence:
            blanks.append(line)
            continue
        if blanks and current:
            segments.append(Segment("\n".join(current), "\n" + "".join(b + "\n" for b in blanks)))
            current = []
        elif blanks:
            current.extend(blanks)
        blanks = []
        current.append(line)
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
    if current:
        segments.append(Segment("\n".join(current), ""))
    lead = "".join(b + "\n" for b in lead_blank)
    tail = "\n".join(blanks)
    if segments and blanks:
        tail = "\n" + tail
    elif not segments:
        lead, tail = text, ""
    return Layout(lead, segments, tail)


def join_layout(layout: Layout, texts: list[str] | None = None) -> str:
    parts = [layout.lead]
    for index, seg in enumerate(layout.segments):
        parts.append(texts[index] if texts is not None else seg.text)
        parts.append(seg.sep)
    parts.append(layout.tail)
    return "".join(parts)


_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


def _hard_cut(text: str, budget: int) -> Segment:
    """The longest head of ``text`` within budget, cut at whitespace when possible."""
    cut = max(text.rfind("\n", 0, budget), text.rfind(" ", 0, budget))
    if cut > 0:
        return Segment(text[:cut], text[cut])
    return Segment(text[:budget], "")


def _split_oversized(text: str, budget: int) -> list[Segment]:
    """Sentence-packed pieces whose ``sep`` is the exact source text between them."""
    parts: list[Segment] = []
    pos = 0
    for match in _SENTENCE_END.finditer(text):
        parts.append(Segment(text[pos : match.start()], match.group()))
        pos = match.end()
    parts.append(Segment(text[pos:], ""))
    pieces: list[Segment] = []
    current: Segment | None = None
    for part in parts:
        sentence = part.text
        while len(sentence) > budget:
            if current is not None:
                pieces.append(current)
                current = None
            head = _hard_cut(sentence, budget)
            pieces.append(head)
            sentence = sentence[len(head.text) + len(head.sep) :]
        if not sentence:
            if current is not None:
                current.sep += part.sep
            elif pieces:
                pieces[-1].sep += part.sep
            continue
        if current is None:
            current = Segment(sentence, part.sep)
        elif len(current.text) + len(current.sep) + len(sentence) > budget:
            pieces.append(current)
            current = Segment(sentence, part.sep)
        else:
            current = Segment(current.text + current.sep + sentence, part.sep)
    if current is not None:
        pieces.append(current)
    return pieces


def pack_segments(
    segments: list[Segment], budget: int, *, keep_code: bool = False
) -> list[Segment]:
    """Greedy-pack consecutive segments into chunks of at most ``budget`` chars.

    A fenced code block that fits is always a chunk of its own; with
    ``keep_code`` it is never split, whatever its size.
    """
    chunks: list[Segment] = []
    current: Segment | None = None
    for seg in segments:
        if _is_code_block(seg.text) and (keep_code or len(seg.text) <= budget):
            if current is not None:
                chunks.append(current)
                current = None
            chunks.append(Segment(seg.text, seg.sep))
            continue
        if len(seg.text) > budget:
            if current is not None:
                chunks.append(current)
                current = None
            pieces = _split_oversized(seg.text, budget)
            chunks.extend(pieces[:-1])
            chunks.append(Segment(pieces[-1].text, pieces[-1].sep + seg.sep))
            continue
        if current is None:
            current = Segment(seg.text, seg.sep)
        elif len(current.text) + len(current.sep) + len(seg.text) <= budget:
            current = Segment(current.text + current.sep + seg.text, seg.sep)
        else:
            chunks.append(current)
            current = Segment(seg.text, seg.sep)
    if current is not None:
        chunks.append(current)
    return chunks


def chunk_text(text: str, budget: int) -> list[str]:
    return [c.text for c in pack_segments(split_blocks(text).segments, budget)]


# -- summarize -------------------------------------------------------------

_LENGTH_WORDS = {"short": 80, "medium": 200, "long": 400}

_STYLE_INSTRUCTIONS = {
    "brief": "Write a concise summary of {words} words or fewer as one or two plain paragraphs.",
    "executive": (
        "Write an executive summary of about {words} words: a one-line headline, then the "
        "context, the key findings or figures, and the decisions or next steps it calls for."
    ),
    "bullet": (
        "Write the summary as a bulleted list of the key points (about {words} words in "
        "total), one point per line, each line starting with '- '."
    ),
    "structured": (
        "Return ONLY a JSON object with these keys: title (string), document_type (string), "
        "summary (string, about {words} words), parties (list of strings), dates (list of "
        '{{"label","value"}}), amounts (list of {{"label","value"}}), obligations (list of '
        "strings), key_points (list of strings). Use only facts stated in the notes."
    ),
}

_MAP_INSTRUCTION = (
    "You condense one excerpt of a longer document into dense notes for a later summary. "
    "Keep every party, date, amount, figure, obligation and decision exactly as written. "
    "Plain text, no preamble."
)


def _language_clause(language: str) -> str:
    if language == "auto":
        return "Write in the same language as the document."
    return f"Write in {language_name(language)}."


def parse_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in a model reply, tolerating fences and preamble."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


@dataclass
class SummaryResult:
    summary: str
    key_facts: dict[str, Any] | None
    chunks: int
    calls: int
    warnings: list[str]


async def summarize(
    text: str,
    chat: Chat,
    *,
    style: SummaryStyle = "brief",
    length: SummaryLength = "medium",
    language: str = "auto",
    context_length: int | None = None,
) -> SummaryResult:
    """Map-reduce summary: notes per chunk, then reduce until one call fits."""
    if not text.strip():
        raise TransformError("nothing to summarize: the document is empty")
    log = CallLog()
    ctx = context_length or DEFAULT_CONTEXT_TOKENS
    words = _LENGTH_WORDS[length]
    final_tokens = min(max(256, words * 3), ctx // 3)
    note_tokens = min(512, ctx // 6)
    final_budget = input_budget_chars(context_length, final_tokens)
    map_budget = input_budget_chars(context_length, note_tokens)

    notes = [text.strip()]
    chunks = 1
    if len(text) > final_budget:
        pieces = chunk_text(text, map_budget)
        chunks = len(pieces)
        notes = await _condense(pieces, chat, log, note_tokens)
        # Reduce hierarchically until the joined notes fit one final call.
        while len("\n\n".join(notes)) > final_budget and len(notes) > 1:
            regrouped = chunk_text("\n\n".join(notes), map_budget)
            notes = await _condense(regrouped, chat, log, note_tokens)

    instruction = _STYLE_INSTRUCTIONS[style].format(words=words)
    source_label = "Document" if chunks == 1 else "Notes covering the whole document, in order"
    messages = [
        {
            "role": "system",
            "content": f"You summarize business documents faithfully. {instruction} "
            f"{_language_clause(language)} Never invent facts.",
        },
        {"role": "user", "content": f"{source_label}:\n\n" + "\n\n".join(notes)},
    ]
    output = await log.ask(chat, messages, final_tokens)
    key_facts = None
    summary = output
    if style == "structured":
        key_facts = parse_json_object(output)
        if key_facts is None:
            log.warnings.append("the model did not return valid JSON; showing its raw answer")
        else:
            summary = str(key_facts.get("summary") or "")
    return SummaryResult(summary, key_facts, chunks, log.calls, log.warnings)


async def _condense(pieces: list[str], chat: Chat, log: CallLog, max_tokens: int) -> list[str]:
    notes = []
    total = len(pieces)
    for index, piece in enumerate(pieces, start=1):
        messages = [
            {"role": "system", "content": _MAP_INSTRUCTION},
            {"role": "user", "content": f"Excerpt {index} of {total}:\n\n{piece}"},
        ]
        notes.append(await log.ask(chat, messages, max_tokens))
    return notes


# -- translate -------------------------------------------------------------


@dataclass
class GlossaryCheck:
    term: str
    source_count: int
    output_count: int

    @property
    def preserved(self) -> bool:
        return self.output_count >= self.source_count


def glossary_report(source: str, output: str, terms: list[str]) -> list[GlossaryCheck]:
    return [
        GlossaryCheck(term, source.count(term), output.count(term))
        for term in terms
        if term and source.count(term)
    ]


@dataclass
class TranslationResult:
    translation: str
    chunks: int
    calls: int
    glossary: list[GlossaryCheck]
    warnings: list[str]


def _translate_messages(
    chunk: str, source: str, target: str, preserve_formatting: bool, terms: list[str]
) -> list[dict[str, str]]:
    src = "the source language" if source == "auto" else language_name(source)
    rules = [
        f"Translate the user's text from {src} into {language_name(target)}.",
        "Output only the translation: no notes, no preamble, no quotation marks around it.",
    ]
    if preserve_formatting:
        rules.append(
            "Preserve the formatting exactly: line breaks, markdown headings, lists, tables, "
            "links, numbers and inline code stay where they are."
        )
    if terms:
        rules.append(
            "These terms must be copied unchanged, character for character: "
            + "; ".join(f'"{t}"' for t in terms)
            + "."
        )
    return [
        {"role": "system", "content": " ".join(rules)},
        {"role": "user", "content": chunk},
    ]


def _is_code_block(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("```") and stripped.endswith("```") and len(stripped) > 3


async def translate(
    text: str,
    chat: Chat,
    *,
    target: str,
    source: str = "auto",
    preserve_formatting: bool = True,
    glossary: list[str] | None = None,
    context_length: int | None = None,
) -> TranslationResult:
    """Chunked translation reassembled with the source's own separators."""
    if not text.strip():
        raise TransformError("nothing to translate: the text is empty")
    terms = [t.strip() for t in glossary or [] if t.strip()]
    log = CallLog()
    ctx = context_length or DEFAULT_CONTEXT_TOKENS
    # Glossary terms ride in every system prompt: budget them like the source text.
    present = [t for t in terms if t in text]
    glossary_tokens = sum(len(t) + 4 for t in present) // CHARS_PER_TOKEN
    available = ctx - PROMPT_OVERHEAD_TOKENS - glossary_tokens
    if available * 0.4 * CHARS_PER_TOKEN < MIN_CHUNK_CHARS:
        with_glossary = f" with a {len(present)}-term glossary" if present else ""
        raise TransformError(
            f"this model's {ctx}-token context leaves no room for text{with_glossary}; "
            "shorten the glossary or use a model with a larger context",
            status_code=413,
        )
    # Output is about as long as input, so a chunk takes at most ~40% of the window.
    budget = int(available * 0.4) * CHARS_PER_TOKEN
    layout = split_blocks(text)
    chunks = pack_segments(layout.segments, budget, keep_code=preserve_formatting)
    translated: list[str] = []
    for chunk in chunks:
        if preserve_formatting and _is_code_block(chunk.text):
            translated.append(chunk.text)
            continue
        max_tokens = min(
            available - len(chunk.text) // CHARS_PER_TOKEN,
            int(len(chunk.text) / CHARS_PER_TOKEN * 1.8) + 64,
        )
        chunk_terms = [t for t in present if t in chunk.text]
        messages = _translate_messages(
            chunk.text, source, target, preserve_formatting, chunk_terms
        )
        translated.append(await log.ask(chat, messages, max(64, max_tokens)))
    out = join_layout(Layout(layout.lead, chunks, layout.tail), translated)
    report = glossary_report(text, out, terms)
    for check in report:
        if not check.preserved:
            log.warnings.append(
                f'glossary term "{check.term}" appears {check.source_count}x in the source '
                f"but {check.output_count}x in the translation"
            )
    return TranslationResult(out, len(chunks), log.calls, report, log.warnings)
