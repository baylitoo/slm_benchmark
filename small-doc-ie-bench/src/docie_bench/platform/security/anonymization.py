"""Per-entity-type anonymization operators over detected PII spans.

Detection is pluggable through :class:`Detector`; the default is the shared
detection service (``detection.detect``: pattern rules, French business
identifiers, optionally an encoder model). Operators:

- ``placeholder``: ``[EMAIL_1]``, stable per value (same numbering as pii.py)
- ``mask``: keep the last N characters, mask the rest (separators kept)
- ``redact``: remove the value
- ``hash``: keyed SHA-256 (HMAC, per-tenant salt) hex prefix
- ``pseudonymize``: realistic fake value, deterministic per value and tenant

Only ``placeholder``, ``hash`` and ``pseudonymize`` produce request-unique
tokens, so only those can be restored by :func:`restore`.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import random
import re
import string
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from docie_bench.agents import pii
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import detection
from docie_bench.settings import get_settings

OperatorName = Literal["placeholder", "mask", "redact", "hash", "pseudonymize"]
OPERATORS: tuple[OperatorName, ...] = ("placeholder", "mask", "redact", "hash", "pseudonymize")
REVERSIBLE_OPERATORS = frozenset({"placeholder", "hash", "pseudonymize"})


class OperatorConfig(BaseModel):
    op: OperatorName = "placeholder"
    keep_last: int = Field(default=4, ge=0, le=64, description="mask: characters left visible")
    mask_char: str = Field(default="*", min_length=1, max_length=1)
    length: int = Field(default=12, ge=8, le=64, description="hash: hex characters kept")


class SpanLike(Protocol):
    @property
    def type(self) -> str: ...
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...


class Detector(Protocol):
    def __call__(self, text: str, *, entity_types: list[str] | None) -> Sequence[SpanLike]: ...


def regex_detector(text: str, *, entity_types: list[str] | None) -> Sequence[SpanLike]:
    """Baseline detector: the dependency-free analyzer from ``agents/pii.py``."""
    return pii.analyze(text, entity_types)


def service_detector(
    *,
    analyzers: Sequence[str] = ("regex",),
    guard_model: str | ModelProfile | None = None,
    min_score: float | None = None,
) -> Detector:
    """A detector over the shared detection service. Raises ``DetectionError``
    when the ``model`` analyzer cannot run."""

    def run(text: str, *, entity_types: list[str] | None) -> Sequence[SpanLike]:
        return detection.detect(
            text,
            entity_types=entity_types,
            analyzers=analyzers,
            guard_model=guard_model,
            min_score=min_score,
        )

    return run


default_detector: Detector = service_detector()

SUPPORTED_ENTITY_TYPES: tuple[str, ...] = tuple(detection.REGEX_TYPES)


@dataclass(frozen=True)
class AnonymizedItem:
    type: str
    start: int
    end: int
    operator: OperatorName
    replacement: str
    reversible: bool


@dataclass
class AnonymizationResult:
    text: str
    items: list[AnonymizedItem]
    # token -> original value, for the reversible operators only.
    mapping: dict[str, str] = field(default_factory=dict)


_PROCESS_SALT = os.urandom(32).hex()


def tenant_key(tenant_id: str) -> bytes:
    """Per-tenant HMAC key for ``hash`` and ``pseudonymize``.

    Salt source: ``ANONYMIZE_HASH_SALT``, else ``API_KEY_ENCRYPTION_KEY``, else
    a random per-process salt (hashes then change on restart rather than
    falling back to a guessable unsalted digest).
    """
    salt = os.environ.get("ANONYMIZE_HASH_SALT", "").strip()
    if not salt:
        salt = get_settings().api_key_encryption_key.get_secret_value().strip()
    if not salt:
        salt = _PROCESS_SALT
    return hashlib.sha256(f"{salt}\0{tenant_id}".encode()).digest()


def salt_configured() -> bool:
    return bool(
        os.environ.get("ANONYMIZE_HASH_SALT", "").strip()
        or get_settings().api_key_encryption_key.get_secret_value().strip()
    )


def _digest(key: bytes, entity_type: str, value: str, attempt: int = 0) -> str:
    message = f"{entity_type}\0{value}\0{attempt}".encode()
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def mask_value(value: str, *, keep_last: int, mask_char: str) -> str:
    """Mask alphanumerics except the last ``keep_last``; separators stay."""
    visible = 0
    out: list[str] = []
    for char in reversed(value):
        if char.isalnum():
            if visible < keep_last:
                out.append(char)
                visible += 1
            else:
                out.append(mask_char)
        else:
            out.append(char)
    return "".join(reversed(out))


# --- pseudonyms --------------------------------------------------------------

_FIRST_NAMES = (
    "Camille", "Louis", "Chloé", "Hugo", "Léa", "Lucas", "Manon", "Jules", "Inès", "Arthur",
    "Sarah", "Nathan", "Emma", "Gabriel", "Alice", "Paul", "Julie", "Thomas", "Claire", "Antoine",
    "Olivia", "James", "Emily", "Oliver", "Grace", "Henry", "Sophie", "Daniel", "Lucy", "Samuel",
)
_LAST_NAMES = (
    "Martin", "Bernard", "Dubois", "Lefebvre", "Moreau", "Laurent", "Girard", "Roux", "Fournier",
    "Mercier", "Blanc", "Garnier", "Faure", "Chevalier", "Robin", "Morel", "Smith", "Johnson",
    "Walker", "Taylor", "Clarke", "Turner", "Bennett", "Harris", "Cooper", "Hughes", "Wright",
    "Parker", "Evans", "Collins",
)
_CITIES = (
    "Lyon", "Nantes", "Rennes", "Lille", "Bordeaux", "Toulouse", "Grenoble", "Dijon", "Angers",
    "Reims", "Tours", "Metz", "Brest", "Annecy", "Poitiers", "Limoges", "Leeds", "Bristol",
    "Glasgow", "Cardiff", "Oxford", "Brighton", "York", "Boston", "Denver", "Portland", "Austin",
    "Seattle", "Phoenix", "Ottawa",
)
_ORG_SUFFIXES = ("SAS", "SARL", "Ltd", "Group", "Partners", "Industries")


def _shuffle_digits(rng: random.Random, value: str, keep_prefix: int = 0) -> str:
    out: list[str] = []
    for index, char in enumerate(value):
        out.append(str(rng.randrange(10)) if char.isdigit() and index >= keep_prefix else char)
    return "".join(out)


def _luhn_fix(digits: str) -> str:
    body = digits[:-1]
    for check in range(10):
        if pii._luhn_ok(body + str(check)):
            return body + str(check)
    return digits


def _fake_card(rng: random.Random, value: str) -> str:
    shuffled = _shuffle_digits(rng, value)
    digits = _luhn_fix("".join(c for c in shuffled if c.isdigit()))
    it = iter(digits)
    return "".join(next(it) if c.isdigit() else c for c in shuffled)


def _fake_iban(rng: random.Random, value: str) -> str:
    compact = value.replace(" ", "")
    country = compact[:2]
    bban = "".join(str(rng.randrange(10)) for _ in compact[4:])
    numeric = "".join(str(int(c, 36)) for c in bban + country + "00")
    check = 98 - int(numeric) % 97
    fake = f"{country}{check:02d}{bban}"
    if " " in value:
        fake = " ".join(fake[i : i + 4] for i in range(0, len(fake), 4))
    return fake


def _fake_name(rng: random.Random) -> str:
    return f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"


def _fake_for(entity_type: str, value: str, rng: random.Random) -> str:
    kind = entity_type.upper()
    if kind == "EMAIL":
        first, last = rng.choice(_FIRST_NAMES), rng.choice(_LAST_NAMES)
        local = f"{first}.{last}{rng.randrange(10, 100)}".lower()
        local = local.translate(str.maketrans("éèêëïîôç", "eeeeiioc"))
        return f"{local}@example.com"
    if kind == "PHONE":
        return _shuffle_digits(rng, value, keep_prefix=3 if value.startswith("+") else 2)
    if kind == "CREDIT_CARD":
        return _fake_card(rng, value)
    if kind == "IBAN":
        return _fake_iban(rng, value)
    if kind == "IP_ADDRESS":
        return f"10.{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"
    if kind == "NATIONAL_ID":
        return _shuffle_digits(rng, value, keep_prefix=1)
    if kind in {"PERSON", "PER", "NAME"}:
        return _fake_name(rng)
    if kind in {"LOCATION", "LOC", "CITY", "GPE"}:
        return rng.choice(_CITIES)
    if kind in {"ORGANIZATION", "ORG", "COMPANY"}:
        return f"{rng.choice(_LAST_NAMES)} {rng.choice(_ORG_SUFFIXES)}"
    alphabet = string.ascii_uppercase + string.digits
    return f"{kind}-" + "".join(rng.choice(alphabet) for _ in range(6))


def pseudonym(entity_type: str, value: str, key: bytes, attempt: int = 0) -> str:
    seed = int(_digest(key, entity_type, value, attempt)[:16], 16)
    # Seeded from a keyed HMAC: determinism is the point, not secrecy.
    return _fake_for(entity_type, value, random.Random(seed))  # noqa: S311


# --- engine ------------------------------------------------------------------


_LETTER = r"[^\W\d_]"


def _edge_ok(edge: str, neighbour: str) -> bool:
    """Whether :func:`restore` matches a token edge next to ``neighbour``."""
    if not edge or not neighbour:
        return True
    return not (
        (edge.isdigit() and neighbour.isdigit())
        or (re.match(_LETTER, edge) and re.match(_LETTER, neighbour))
    )


def _guard(edge: str, *, ahead: bool) -> str:
    if edge.isdigit():
        cls = r"\d"
    elif re.match(_LETTER, edge or "_"):
        cls = _LETTER
    else:
        return ""
    return f"(?!{cls})" if ahead else f"(?<!{cls})"


@dataclass
class _Tokens:
    """Per-request token bookkeeping so a token maps back to exactly one value."""

    key: bytes
    source: str = ""
    counters: dict[str, int] = field(default_factory=dict)  # placeholder numbering per type
    by_value: dict[tuple[str, str, str], str] = field(default_factory=dict)
    owner: dict[str, str] = field(default_factory=dict)  # token -> original value
    originals: set[str] = field(default_factory=set)
    # value -> (left, right) source neighbours of each occurrence
    neighbours: dict[str, set[tuple[str, str]]] = field(default_factory=dict)

    def _restorable(self, token: str, value: str) -> bool:
        return all(
            _edge_ok(token[:1], left) and _edge_ok(token[-1:], right)
            for left, right in self.neighbours.get(value, ())
        )

    def unique(self, op: str, entity_type: str, value: str, make: Callable[[int], str]) -> str:
        cache_key = (op, entity_type, value)
        if cache_key in self.by_value:
            return self.by_value[cache_key]
        for attempt in range(64):
            token = make(attempt)
            if (
                token
                and token not in self.owner
                and token not in self.originals
                and token not in self.source
                and self._restorable(token, value)
            ):
                break
        else:
            token = f"{make(0)}~{len(self.owner) + 1}"
        self.by_value[cache_key] = token
        self.owner[token] = value
        return token


def _replace(
    entity_type: str, value: str, config: OperatorConfig, tokens: _Tokens
) -> str:
    if config.op == "redact":
        return ""
    if config.op == "mask":
        return mask_value(value, keep_last=config.keep_last, mask_char=config.mask_char)
    if config.op == "placeholder":
        index = tokens.counters.get(entity_type, 0)

        def numbered(attempt: int) -> str:
            tokens.counters[entity_type] = index + 1 + attempt
            return f"[{entity_type}_{index + 1 + attempt}]"

        return tokens.unique("placeholder", entity_type, value, numbered)
    if config.op == "hash":
        return tokens.unique(
            "hash",
            entity_type,
            value,
            lambda attempt: _digest(tokens.key, entity_type, value, attempt)[: config.length],
        )
    return tokens.unique(
        "pseudonymize",
        entity_type,
        value,
        lambda attempt: pseudonym(entity_type, value, tokens.key, attempt),
    )


def anonymize_text(
    text: str,
    *,
    tenant_id: str,
    entity_types: list[str] | None = None,
    operators: dict[str, OperatorConfig] | None = None,
    default_operator: OperatorConfig | None = None,
    detector: Detector = default_detector,
) -> AnonymizationResult:
    """Detect PII in ``text`` and apply the per-type operator to each span."""
    wanted = [t.upper() for t in entity_types] if entity_types is not None else None
    spans = sorted(detector(text, entity_types=wanted), key=lambda s: s.start)
    per_type = {k.upper(): v for k, v in (operators or {}).items()}
    fallback = default_operator or OperatorConfig()
    tokens = _Tokens(key=tenant_key(tenant_id), source=text)
    tokens.originals = {text[s.start : s.end] for s in spans}
    for s in spans:
        tokens.neighbours.setdefault(text[s.start : s.end], set()).add(
            (text[s.start - 1 : s.start], text[s.end : s.end + 1])
        )

    pieces: list[str] = []
    items: list[AnonymizedItem] = []
    cursor = 0
    for span in spans:
        if span.start < cursor:
            continue  # overlapping span from a detector that does not resolve overlaps
        value = text[span.start : span.end]
        config = per_type.get(span.type.upper(), fallback)
        replacement = _replace(span.type.upper(), value, config, tokens)
        pieces.append(text[cursor : span.start])
        pieces.append(replacement)
        cursor = span.end
        items.append(
            AnonymizedItem(
                type=span.type.upper(),
                start=span.start,
                end=span.end,
                operator=config.op,
                replacement=replacement,
                reversible=config.op in REVERSIBLE_OPERATORS,
            )
        )
    pieces.append(text[cursor:])
    return AnonymizationResult(text="".join(pieces), items=items, mapping=dict(tokens.owner))


def restore(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    """Single-pass restore of every token in ``text``; returns (text, count).

    One alternation (longest token first) so a restored value is never
    rescanned for another token. A token edge that is a letter (digit) must
    not touch another letter (digit), so "York" is not restored inside
    "New Yorker" while "+33 6 ... 78now" still restores.
    """
    if not mapping:
        return text, 0

    def _alternative(token: str) -> str:
        return f"{_guard(token[:1], ahead=False)}{re.escape(token)}{_guard(token[-1:], ahead=True)}"

    ordered = sorted(mapping, key=len, reverse=True)
    pattern = re.compile("|".join(_alternative(t) for t in ordered))
    count = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return mapping[match.group()]

    return pattern.sub(_sub, text), count
