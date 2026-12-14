"""Shared PII detection service: regex + encoder-guard analyzers, merged spans.

Wraps the security proxy's building blocks (``agents.pii`` regexes and the
``agents.guard`` encoder call) so the PII, anonymize and audit surfaces all
detect the same way. Entry points: :func:`detect` (sync) and
:func:`detect_async` (inside an event loop).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from docie_bench.agents import pii
from docie_bench.agents.guard import _placeholder_type, guard_analyze
from docie_bench.llm.model_profiles import ModelProfile

Analyzer = Literal["regex", "model"]

REGEX_TYPES: dict[str, str] = {
    "EMAIL": "Email address",
    "IBAN": "Bank account number (IBAN, mod-97 checked)",
    "CREDIT_CARD": "Payment card number (Luhn checked)",
    "NATIONAL_ID": "US SSN or French social security number (NIR)",
    "PHONE": "Phone number (international, French or North-American form)",
    "IP_ADDRESS": "IPv4 address",
    "FR_SIRET": "French establishment number (SIRET, keyword-anchored, Luhn checked)",
    "FR_SIREN": "French company number (SIREN, keyword-anchored, Luhn checked)",
    "FR_VAT": "French intra-community VAT number (key checked)",
}

# Zero-shot label sent to the guard encoder -> (type, description).
MODEL_LABELS: dict[str, tuple[str, str]] = {
    "person": ("PERSON", "Person name"),
    "organization": ("ORGANIZATION", "Company or organization name"),
    "address": ("ADDRESS", "Postal address"),
    "date of birth": ("DATE_OF_BIRTH", "Date of birth"),
    "email": ("EMAIL", "Email address"),
    "phone number": ("PHONE", "Phone number"),
    "iban": ("IBAN", "Bank account number"),
    "credit card number": ("CREDIT_CARD", "Payment card number"),
    "social security number": ("NATIONAL_ID", "National identifier"),
    "passport number": ("PASSPORT", "Passport number"),
}
_MODEL_TYPE_OF = {_placeholder_type(label): t for label, (t, _) in MODEL_LABELS.items()}


class PiiSpan(BaseModel):
    """One detected span; ``start``/``end`` are code-point offsets into the text."""

    type: str
    start: int
    end: int
    text: str
    score: float
    analyzer: Analyzer


class DetectionError(Exception):
    """The model analyzer could not run (bad selector, model down, bad answer)."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char) * (2 if index % 2 else 1)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


_AFTER_KEYWORD = r"\b(?:\s*n[°o]\.?)?\W{0,5}"
# Plain or non-breaking space: French typography groups digits with U+00A0/U+202F.
_SP = r"[ \xa0\u202f]?"
_SIRET = re.compile(
    r"\bSIRET" + _AFTER_KEYWORD + rf"(\d{{3}}{_SP}\d{{3}}{_SP}\d{{3}}{_SP}\d{{3}}{_SP}\d{{2}})\b",
    re.IGNORECASE,
)
_SIREN = re.compile(
    r"\bSIREN" + _AFTER_KEYWORD + rf"(\d{{3}}{_SP}\d{{3}}{_SP}\d{{3}})\b(?!{_SP}\d)",
    re.IGNORECASE,
)
_FR_VAT = re.compile(rf"\bFR{_SP}(\d{{2}}){_SP}(\d{{3}}{_SP}\d{{3}}{_SP}\d{{3}})\b")
_SPACES = re.compile(r"[ \xa0\u202f]")


def _french_business_ids(text: str) -> list[PiiSpan]:
    spans: list[PiiSpan] = []
    for kind, pattern in (("FR_SIRET", _SIRET), ("FR_SIREN", _SIREN)):
        for match in pattern.finditer(text):
            if _luhn(_SPACES.sub("", match.group(1))):
                spans.append(_regex_span(kind, text, match.start(1), match.end(1)))
    for match in _FR_VAT.finditer(text):
        siren = _SPACES.sub("", match.group(2))
        if int(match.group(1)) == (12 + 3 * (int(siren) % 97)) % 97:
            spans.append(_regex_span("FR_VAT", text, match.start(), match.end()))
    return spans


def _regex_span(kind: str, text: str, start: int, end: int) -> PiiSpan:
    return PiiSpan(
        type=kind, start=start, end=end, text=text[start:end], score=1.0, analyzer="regex"
    )


def detect_regex(text: str, entity_types: Iterable[str] | None = None) -> list[PiiSpan]:
    """Regex analyzer: ``agents.pii`` plus the French business identifiers.

    A keyword-anchored French identifier wins over the generic digit-run types
    it overlaps (a SIRET is 14 Luhn-valid digits, i.e. also a "card").
    """
    wanted = set(entity_types) if entity_types is not None else set(REGEX_TYPES)
    extras = _french_business_ids(text)
    base_types = [t for t in pii.PII_TYPES if t in wanted]
    base = [
        _regex_span(e.type, text, e.start, e.end)
        for e in (pii.analyze(text, base_types) if base_types else [])
    ]
    base = [b for b in base if not any(b.start < x.end and x.start < b.end for x in extras)]
    kept = [*base, *(x for x in extras if x.type in wanted)]
    return sorted(kept, key=lambda s: (s.start, s.end))


def model_labels(entity_types: Iterable[str] | None) -> list[str]:
    wanted = set(entity_types) if entity_types is not None else None
    return [label for label, (t, _) in MODEL_LABELS.items() if wanted is None or t in wanted]


def merge_spans(spans: Iterable[PiiSpan]) -> list[PiiSpan]:
    """Non-overlapping spans: higher score wins, then the longer span.

    Remaining ties break on position, analyzer and type so the output is
    deterministic; result is sorted by (start, end).
    """
    ranked = sorted(
        spans, key=lambda s: (-s.score, -(s.end - s.start), s.start, s.analyzer, s.type)
    )
    kept: list[PiiSpan] = []
    for span in ranked:
        if any(span.start < k.end and k.start < span.end for k in kept):
            continue
        kept.append(span)
    return sorted(kept, key=lambda s: (s.start, s.end))


def resolve_guard(selector: str) -> ModelProfile:
    """Selector (deployment name, profile, ``store:<name>``) -> guard profile."""
    from docie_bench.serving.placement_resolver import PlacementError
    from docie_bench.serving.profile_resolver import (
        ProfileResolutionError,
        resolve_extraction_profile,
    )

    try:
        return resolve_extraction_profile(model_profile=selector)
    except ProfileResolutionError as exc:
        raise DetectionError(str(exc), status_code=400) from exc
    except PlacementError as exc:
        raise DetectionError(str(exc), status_code=409) from exc


async def _model_spans(
    text: str,
    *,
    guard: ModelProfile,
    labels: list[str],
    min_score: float | None,
    transport: httpx.AsyncBaseTransport | None,
) -> list[PiiSpan]:
    from docie_bench.agents.guard import GuardAnalysisError

    # guard_analyze drops the encoder's scores; read them off the raw payload.
    payloads: list[dict[str, Any]] = []

    async def capture(response: httpx.Response) -> None:
        await response.aread()
        try:
            body = response.json()
        except ValueError:
            return
        if isinstance(body, dict):
            payload = body.get("docie_encoder")
            if not isinstance(payload, dict):
                try:
                    payload = json.loads(body["choices"][0]["message"]["content"])
                except (LookupError, TypeError, ValueError):
                    payload = None
            if isinstance(payload, dict):
                payloads.append(payload)

    hooks = {"response": [capture]}
    async with httpx.AsyncClient(transport=transport, event_hooks=hooks) as client:
        try:
            result = await guard_analyze(
                text,
                guard=guard,
                http_client=client,
                labels=labels,
                threshold=min_score,
            )
        except GuardAnalysisError as exc:
            raise DetectionError(exc.message, status_code=502) from exc

    # Keyed by the validated span (same rule as guard._parse_entities) so repeated
    # values keep their own score.
    scores: dict[tuple[str, str, int], float] = {}
    for payload in payloads:
        for item in payload.get("entities") or []:
            if not isinstance(item, dict):
                continue
            value = str(item.get("value", ""))
            start = item.get("start")
            if not isinstance(start, int) or text[start : start + len(value)] != value:
                start = text.find(value)
            key = (_placeholder_type(str(item.get("type", ""))), value, start)
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            scores[key] = max(scores.get(key, 0.0), score)

    return [
        PiiSpan(
            type=_MODEL_TYPE_OF.get(e.type, e.type),
            start=e.start,
            end=e.end,
            text=e.value,
            score=scores.get((e.type, e.value, e.start), 0.0),
            analyzer="model",
        )
        for e in result.entities
    ]


async def detect_async(
    text: str,
    *,
    entity_types: Sequence[str] | None = None,
    analyzers: Sequence[str] = ("regex",),
    guard_model: str | ModelProfile | None = None,
    min_score: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[PiiSpan]:
    """Detect PII in ``text``; see :func:`detect`. ``transport`` is a test seam."""
    spans: list[PiiSpan] = []
    if "regex" in analyzers:
        spans.extend(detect_regex(text, entity_types))
    if "model" in analyzers:
        if guard_model is None:
            raise DetectionError("the model analyzer needs a guard model", status_code=400)
        guard = resolve_guard(guard_model) if isinstance(guard_model, str) else guard_model
        labels = model_labels(entity_types)
        if labels:
            spans.extend(
                await _model_spans(
                    text, guard=guard, labels=labels, min_score=min_score, transport=transport
                )
            )
    wanted = set(entity_types) if entity_types is not None else None
    return merge_spans(
        s for s in spans if s.score >= (min_score or 0.0) and (wanted is None or s.type in wanted)
    )


def detect(
    text: str,
    *,
    entity_types: Sequence[str] | None = None,
    analyzers: Sequence[str] = ("regex",),
    guard_model: str | ModelProfile | None = None,
    min_score: float | None = None,
) -> list[PiiSpan]:
    """Detect PII spans in ``text`` (sync).

    ``analyzers``: ``"regex"`` (checksum-validated patterns, score 1.0) and/or
    ``"model"`` (the encoder deployment named by ``guard_model``). Overlaps are
    merged by :func:`merge_spans`. Raises :class:`DetectionError` when the
    model analyzer cannot run. With ``"model"`` this blocks the calling thread
    on the encoder round-trip: from async code use :func:`detect_async`.
    """
    if "model" not in analyzers:
        if "regex" not in analyzers:
            return []
        floor = min_score or 0.0
        return merge_spans(s for s in detect_regex(text, entity_types) if s.score >= floor)
    coro = detect_async(
        text,
        entity_types=entity_types,
        analyzers=analyzers,
        guard_model=guard_model,
        min_score=min_score,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def list_guard_models(records: Sequence[Any] | None = None) -> list[dict[str, str]]:
    """Live encoder deployments usable as the model analyzer."""
    from docie_bench.serving.profile_resolver import _default_live_deployments, _is_live
    from docie_bench.serving.runtime import RuntimeKind

    rows = list(records) if records is not None else _default_live_deployments()
    return sorted(
        (
            {"name": r.spec.name, "model": r.spec.launch.model}
            for r in rows
            if r.spec.launch.runtime == RuntimeKind.ENCODER and _is_live(r)
        ),
        key=lambda m: m["name"],
    )
