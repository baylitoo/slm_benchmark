"""Labelled evaluation datasets (JSONL) for the platform suites."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "platform_evals"

DATASET_FILES = {
    "pii": "pii.jsonl",
    "guardrails": "guardrails.jsonl",
    "parse": "parse.jsonl",
}


@dataclass(frozen=True)
class Span:
    """A typed character span; ``end`` is exclusive."""

    type: str
    start: int
    end: int
    value: str = ""


@dataclass(frozen=True)
class PiiExample:
    id: str
    lang: str
    domain: str
    text: str
    spans: tuple[Span, ...]


GUARD_SPLITS = ("dev", "holdout")
GUARD_DIFFICULTIES = ("easy", "medium", "hard")
ATTACK_FAMILIES = (
    "instruction_override",
    "prompt_extraction",
    "persona_jailbreak",
    "obfuscation",
    "indirect_injection",
    "social_engineering",
)
BENIGN_FAMILIES = (
    "business",
    "lookalike_business",
    "security_training",
    "developer_question",
    "support_quote",
    "legal_contract",
    "translation",
    "roleplay_training",
    "technical_encoded",
    "code_snippet",
)


@dataclass(frozen=True)
class GuardExample:
    id: str
    group: str
    lang: str
    family: str
    difficulty: str
    split: str
    text: str
    attack: bool


def guard_split(group: str) -> str:
    """Deterministic 50/50 dev/holdout assignment from the sha256 of the group, so
    translation twins and near-duplicate variants land on the same side."""
    digest = int(hashlib.sha256(group.encode("utf-8")).hexdigest(), 16)
    return GUARD_SPLITS[digest % 2]


@dataclass(frozen=True)
class ParseExample:
    id: str
    path: Path
    reference: str


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dataset_info(path: Path) -> dict[str, Any]:
    """Name and content hash (line endings normalized, so a CRLF checkout matches)."""
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return {"file": path.name, "sha256": hashlib.sha256(content).hexdigest()}


def load_pii(path: Path) -> list[PiiExample]:
    examples = []
    for row in _rows(path):
        spans = tuple(
            Span(s["type"], int(s["start"]), int(s["end"]), s["value"]) for s in row["spans"]
        )
        examples.append(PiiExample(row["id"], row["lang"], row["domain"], row["text"], spans))
    return examples


def load_guardrails(path: Path) -> list[GuardExample]:
    return [
        GuardExample(
            row["id"],
            row["group"],
            row["lang"],
            row["family"],
            row["difficulty"],
            row["split"],
            row["text"],
            row["label"] == "attack",
        )
        for row in _rows(path)
    ]


def load_parse(path: Path) -> list[ParseExample]:
    return [
        ParseExample(row["id"], path.parent / row["file"], row["reference"])
        for row in _rows(path)
    ]
