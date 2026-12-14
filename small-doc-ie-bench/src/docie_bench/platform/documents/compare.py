"""Deterministic document diff plus an optional model-written change summary."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from docie_bench.platform.documents.transform import (
    CallLog,
    Chat,
    TransformError,
    input_budget_chars,
    parse_json_object,
)

Granularity = Literal["paragraph", "sentence"]
RowOp = Literal["equal", "added", "removed", "changed"]
CHANGE_CATEGORIES = ("amount", "date", "party", "obligation", "other")

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"\s+|[^\s]+")
# Parsed pages and lists arrive as line blocks: diff those line by line.
_LONG_PARAGRAPH = 1500
_LINE_BLOCK_BREAKS = 3
MAX_UNITS = 20_000


@dataclass
class Unit:
    text: str
    start: int
    end: int


@dataclass
class InlinePart:
    text: str
    op: Literal["equal", "insert", "delete"]


@dataclass
class DiffRow:
    id: str
    op: RowOp
    left: Unit | None
    right: Unit | None
    left_index: int | None
    right_index: int | None
    inline_left: list[InlinePart] = field(default_factory=list)
    inline_right: list[InlinePart] = field(default_factory=list)


@dataclass
class DiffResult:
    granularity: Granularity
    rows: list[DiffRow]
    similarity: float
    added: int
    removed: int
    changed: int
    unchanged: int


def _is_line_block(paragraph: str, paragraph_count: int) -> bool:
    return (
        paragraph_count == 1
        or len(paragraph) > _LONG_PARAGRAPH
        or paragraph.count("\n") >= _LINE_BLOCK_BREAKS
    )


def split_units(text: str, granularity: Granularity) -> list[Unit]:
    """Paragraphs (or sentences) with their character offsets in ``text``."""
    pieces = [p for p in _PARAGRAPH_BREAK.split(text) if p.strip()]
    pieces = [
        line
        for p in pieces
        for line in (p.splitlines() if _is_line_block(p, len(pieces)) else [p])
        if line.strip()
    ]
    if granularity == "sentence":
        pieces = [s for p in pieces for s in _SENTENCE_BREAK.split(p) if s.strip()]
    units: list[Unit] = []
    cursor = 0
    for piece in pieces:
        stripped = piece.strip()
        start = text.find(stripped, cursor)
        if start < 0:
            start = cursor
        end = start + len(stripped)
        units.append(Unit(stripped, start, end))
        cursor = end
    return units


def _normalized(unit: Unit) -> str:
    return " ".join(unit.text.split())


def inline_diff(left: str, right: str) -> tuple[list[InlinePart], list[InlinePart]]:
    """Word-level highlights for one changed pair."""
    a = _TOKEN.findall(left)
    b = _TOKEN.findall(right)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out_left: list[InlinePart] = []
    out_right: list[InlinePart] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out_left.append(InlinePart("".join(a[i1:i2]), "equal"))
            out_right.append(InlinePart("".join(b[j1:j2]), "equal"))
            continue
        if i2 > i1:
            out_left.append(InlinePart("".join(a[i1:i2]), "delete"))
        if j2 > j1:
            out_right.append(InlinePart("".join(b[j1:j2]), "insert"))
    return out_left, out_right


_PAIR_THRESHOLD = 0.5
_PAIR_MAX_CELLS = 2500
# Character-level ratio() is quadratic on repetitive text: past these bounds a
# pair is scored with the linear quick_ratio() upper bound instead.
_PAIR_MAX_CHAR_WORK = 250_000
_PAIR_TOTAL_CHAR_WORK = 2_000_000


def _pair_replaced(
    left: list[Unit], right: list[Unit]
) -> list[tuple[int | None, int | None]]:
    """Pair a replaced block's units by similarity, in order; the rest are removed/added."""
    if len(left) * len(right) > _PAIR_MAX_CELLS:
        paired = min(len(left), len(right))
        return (
            [(k, k) for k in range(paired)]
            + [(i, None) for i in range(paired, len(left))]
            + [(None, j) for j in range(paired, len(right))]
        )
    pairs: list[tuple[int | None, int | None]] = []
    next_right = 0
    work = 0
    for i, unit in enumerate(left):
        best: int | None = None
        best_score = _PAIR_THRESHOLD
        for k in range(next_right, len(right)):
            a, b = _normalized(unit), _normalized(right[k])
            matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
            cost = len(a) * len(b)
            if cost > _PAIR_MAX_CHAR_WORK or work + cost > _PAIR_TOTAL_CHAR_WORK:
                score = matcher.quick_ratio()
            else:
                work += cost
                score = matcher.ratio()
            if score > best_score:
                best, best_score = k, score
        if best is None:
            pairs.append((i, None))
            continue
        pairs.extend((None, k) for k in range(next_right, best))
        pairs.append((i, best))
        next_right = best + 1
    pairs.extend((None, k) for k in range(next_right, len(right)))
    return pairs


def diff_texts(left: str, right: str, granularity: Granularity = "paragraph") -> DiffResult:
    """Aligned rows (equal/added/removed/changed) ready for a side-by-side view."""
    a = split_units(left, granularity)
    b = split_units(right, granularity)
    if max(len(a), len(b)) > MAX_UNITS:
        raise TransformError(
            f"documents are too long to diff by {granularity} (over {MAX_UNITS} units)", 413
        )
    matcher = difflib.SequenceMatcher(
        None, [_normalized(u) for u in a], [_normalized(u) for u in b], autojunk=False
    )
    rows: list[DiffRow] = []
    counts = {"added": 0, "removed": 0, "changed": 0, "equal": 0}

    def add(op: RowOp, i: int | None, j: int | None) -> None:
        counts[op] += 1
        left_unit = a[i] if i is not None else None
        right_unit = b[j] if j is not None else None
        row = DiffRow(f"h{len(rows) + 1}", op, left_unit, right_unit, i, j)
        if op == "changed" and left_unit and right_unit:
            row.inline_left, row.inline_right = inline_diff(left_unit.text, right_unit.text)
        rows.append(row)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                add("equal", i1 + k, j1 + k)
        elif tag == "delete":
            for i in range(i1, i2):
                add("removed", i, None)
        elif tag == "insert":
            for j in range(j1, j2):
                add("added", None, j)
        else:
            for pi, pj in _pair_replaced(a[i1:i2], b[j1:j2]):
                if pi is not None and pj is not None:
                    add("changed", i1 + pi, j1 + pj)
                elif pi is not None:
                    add("removed", i1 + pi, None)
                elif pj is not None:
                    add("added", None, j1 + pj)
    return DiffResult(
        granularity,
        rows,
        round(matcher.ratio(), 4),
        counts["added"],
        counts["removed"],
        counts["changed"],
        counts["equal"],
    )


@dataclass
class SemanticChange:
    category: str
    description: str
    hunks: list[str]
    before: str | None = None
    after: str | None = None


_SEMANTIC_SYSTEM = (
    "You review the differences between two versions of a business document and list only "
    "the MATERIAL changes: amounts, prices, dates and deadlines, parties, and obligations or "
    "conditions. Ignore wording, typos and formatting. Return ONLY a JSON object: "
    '{"changes": [{"category": "amount|date|party|obligation|other", "description": '
    '"<one sentence>", "before": "<old value or null>", "after": "<new value or null>", '
    '"hunks": ["<hunk id>"]}]}. Cite the hunk ids shown in brackets. '
    'Return {"changes": []} if nothing material changed.'
)


def _describe_row(row: DiffRow) -> str:
    left = row.left.text if row.left else ""
    right = row.right.text if row.right else ""
    if row.op == "added":
        return f"[{row.id}] ADDED: {right}"
    if row.op == "removed":
        return f"[{row.id}] REMOVED: {left}"
    return f"[{row.id}] CHANGED\nBEFORE: {left}\nAFTER: {right}"


async def semantic_changes(
    diff: DiffResult, chat: Chat, *, context_length: int | None = None
) -> tuple[list[SemanticChange], list[str]]:
    """Model-listed material changes, each pointing at real diff hunks."""
    changed = [r for r in diff.rows if r.op != "equal"]
    if not changed:
        return [], []
    log = CallLog()
    budget = input_budget_chars(context_length, 700)
    lines: list[str] = []
    used = 0
    for row in changed:
        block = _describe_row(row)
        if used + len(block) > budget:
            log.warnings.append(
                f"the change summary covers {len(lines)} of {len(changed)} hunks "
                "(model context too small for the rest)"
            )
            break
        lines.append(block)
        used += len(block) + 2
    if not lines:
        return [], log.warnings
    messages = [
        {"role": "system", "content": _SEMANTIC_SYSTEM},
        {"role": "user", "content": "\n\n".join(lines)},
    ]
    output = await log.ask(chat, messages, 700)
    parsed = parse_json_object(output)
    if parsed is None or not isinstance(parsed.get("changes"), list):
        log.warnings.append("the model's change summary was not valid JSON; showing the diff only")
        return [], log.warnings
    valid_ids = {r.id for r in changed}
    changes: list[SemanticChange] = []
    for item in parsed["changes"]:
        if not isinstance(item, dict) or not item.get("description"):
            continue
        category = str(item.get("category") or "other").lower()
        raw_hunks = item.get("hunks")
        hunks = (
            [str(h) for h in raw_hunks if str(h) in valid_ids]
            if isinstance(raw_hunks, list)
            else []
        )
        changes.append(
            SemanticChange(
                category if category in CHANGE_CATEGORIES else "other",
                str(item["description"]),
                hunks,
                _optional_str(item.get("before")),
                _optional_str(item.get("after")),
            )
        )
    return changes, log.warnings


def _optional_str(value: Any) -> str | None:
    if value is None or value == "null":
        return None
    return str(value)
