"""Answer grounding: split an answer into claims and check each against sources.

Three checkers, cheapest first:

* ``lexical`` -- content-word overlap plus exact match of the claim's numbers,
  amounts and dates. Decides "supported" and "contradicted" (same context,
  different figure) without any model.
* ``nli`` -- a deployed reranker / cross-encoder scores claim vs source spans.
  Relevance is not entailment, so it only ever says supported / unsupported.
* ``llm`` -- a deployed SLM judges the claim against the best spans with a
  constrained JSON verdict; its quote is re-anchored in the source text.

``auto`` runs lexical, escalates what it could not decide to nli (when an
``nli_model`` is given), then to the llm judge (when a ``model`` is given).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import httpx

from docie_bench.extract.grounding import DEFAULT_MATCH_THRESHOLD, ground_evidence
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.llm.openai_client import _clean_content
from docie_bench.llm.response_format import build_response_format, is_generic_style
from docie_bench.schemas.common import OCRBlock

Verdict = Literal["supported", "contradicted", "unsupported"]
Method = Literal["auto", "lexical", "nli", "llm"]

SUPPORT_OVERLAP = 0.8
TOPIC_OVERLAP = 0.5
NLI_TOP_K = 3
LLM_TOP_K = 3
LLM_CONCURRENCY = 4


class VerificationError(Exception):
    """An upstream model call failed; the API maps it to 502."""


@dataclass
class Span:
    source_id: str
    text: str
    start: int
    end: int


@dataclass
class Evidence:
    source_id: str
    quote: str
    start: int
    end: int


@dataclass
class ClaimResult:
    index: int
    text: str
    start: int
    end: int
    verdict: Verdict = "unsupported"
    score: float = 0.0
    method: str = "lexical"
    decided: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    candidates: list[Span] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Claim / span splitting (FR + EN)
# ---------------------------------------------------------------------------

_ABBREVIATIONS = {
    "m", "mm", "mme", "mmes", "mlle", "dr", "pr", "st", "ste", "mr", "mrs", "ms",
    "etc", "cf", "ex", "p", "env", "art", "n", "vs", "e.g", "i.e", "approx", "inc",
    "ltd", "fig", "vol", "jr", "sr",
}
_BOUNDARY = re.compile(r"[.!?;]+[\"'»)\]]*(?=\s)|\n+")
_BULLET = re.compile(r"^\s*(?:[-*•‣·]|\d+[.)])\s+")


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Sentence-ish units with their offsets; decimals and abbreviations stay whole."""
    pieces: list[tuple[str, int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.end()
        if match.group().startswith("."):
            word = re.search(r"([\w.]+?)\.+$", text[start : match.start() + 1])
            token = word.group(1).lower() if word else ""
            if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                continue
        _append_piece(pieces, text, start, end)
        start = end
    _append_piece(pieces, text, start, len(text))
    return pieces


def _append_piece(pieces: list[tuple[str, int, int]], text: str, start: int, end: int) -> None:
    raw = text[start:end]
    bullet = _BULLET.match(raw)
    offset = bullet.end() if bullet else len(raw) - len(raw.lstrip())
    stripped = raw[offset:].rstrip()
    if re.search(r"\w", stripped):
        begin = start + offset
        pieces.append((stripped, begin, begin + len(stripped)))


def split_claims(answer: str) -> list[ClaimResult]:
    return [
        ClaimResult(index=i, text=t, start=s, end=e)
        for i, (t, s, e) in enumerate(split_sentences(answer))
    ]


def source_spans(sources: list[tuple[str, str]]) -> list[Span]:
    return [
        Span(source_id=sid, text=t, start=s, end=e)
        for sid, text in sources
        for t, s, e in split_sentences(text)
    ]


# ---------------------------------------------------------------------------
# Lexical layer
# ---------------------------------------------------------------------------

_STOPWORD_TEXT = """
a an the of to in on at for by with from and or but is are was were be been
it its this that these those as has have had not no do does did will would can
le la les un une des du de d l au aux et ou mais est sont etait ete etre en dans
sur par pour avec sans ce cet cette ces se sa son ses leur leurs qui que qu il
elle ils elles on ne pas plus y
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
    "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "fev": 2, "mar": 3, "apr": 4, "avr": 4, "jun": 6, "jul": 7,
    "juil": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_PATTERNS = (
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b"),
    re.compile(rf"\b(\d{{1,2}})(?:er)?\s+({_MONTH_ALT})\.?\s+(\d{{4}})\b"),
    re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b"),
)
# A leading minus counts only when it is not a range/hyphen ("10-20", "FA-118").
_NUMBER = re.compile(
    r"(?:(?<![\w.,])-)?"
    r"(?:(?<![\w.,])\d{1,3}(?:[ .,]\d{3})+(?:[.,]\d+)?(?!\d)|(?<!\w)\d+(?:[.,]\d+)?(?!\d))"
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", _fold(text))
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def _dates(folded: str) -> tuple[set[str], str]:
    """ISO dates in ``folded`` and the text with them blanked out."""
    found: set[str] = set()
    for index, pattern in enumerate(_DATE_PATTERNS):
        for match in pattern.finditer(folded):
            a, b, c = match.groups()
            try:
                if index == 0:
                    value = date(int(a), int(b), int(c))
                elif index == 1:
                    value = date(int(c), int(b), int(a))
                elif index == 2:
                    value = date(int(c), _MONTHS[b], int(a))
                else:
                    value = date(int(c), _MONTHS[a], int(b))
            except ValueError:
                continue
            found.add(value.isoformat())
        folded = pattern.sub(" ", folded)
    return found, folded


def _number_value(raw: str) -> str:
    """'1 234,56', '1,234.56' and '1234.56' all become '1234.56'; the sign is kept."""
    compact = raw.replace(" ", "")
    sign = "-" if compact.startswith("-") else ""
    compact = compact.lstrip("-")
    if "," in compact and "." in compact:
        decimal = "," if compact.rfind(",") > compact.rfind(".") else "."
    elif compact.count(",") == 1 and len(compact) - compact.rfind(",") - 1 != 3:
        decimal = ","
    elif compact.count(".") == 1 and len(compact) - compact.rfind(".") - 1 != 3:
        decimal = "."
    else:
        decimal = ""
    integer, decimals = compact.rsplit(decimal, 1) if decimal else (compact, "")
    integer = re.sub(r"[.,]", "", integer) or "0"
    value = float(f"{sign}{integer}.{decimals}" if decimals else f"{sign}{integer}")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def facts(text: str) -> tuple[set[str], set[str]]:
    """(dates, numbers) mentioned in ``text``, normalised for exact comparison."""
    dates, rest = _dates(_fold(text))
    numbers = {_number_value(m.group()) for m in _NUMBER.finditer(rest)}
    return dates, numbers


def _overlap(claim_words: set[str], span_words: set[str]) -> float:
    if not claim_words:
        return 0.0
    return len(claim_words & span_words) / len(claim_words)


def lexical_check(claim: ClaimResult, spans: list[Span]) -> None:
    claim_words = _content_words(claim.text)
    claim_dates, claim_numbers = facts(claim.text)
    claim_facts = claim_dates | claim_numbers
    ranked: list[tuple[float, Span, set[str], set[str]]] = []
    for span in spans:
        span_dates, span_numbers = facts(span.text)
        overlap = _overlap(claim_words, _content_words(span.text))
        ranked.append((overlap, span, span_dates, span_numbers))
    ranked.sort(key=lambda item: item[0], reverse=True)
    claim.candidates = [span for _, span, _, _ in ranked[:max(NLI_TOP_K, LLM_TOP_K)]]
    if not ranked:
        return
    best_overlap, best, _, _ = ranked[0]
    claim.score = round(best_overlap, 4)
    negated = _negated(claim.text)

    if claim_facts:
        holding = [
            (ov, span) for ov, span, d, n in ranked
            if claim_facts <= (d | n) and (ov >= TOPIC_OVERLAP or not claim_words)
        ]
        if holding and _negated(holding[0][1].text) == negated:
            ov, span = holding[0]
            _decide(claim, "supported", max(ov, 0.9) if claim_words else 1.0, [span])
            return
        everywhere = set().union(*(d | n for _, _, d, n in ranked))
        for ov, span, d, n in ranked:
            if ov < TOPIC_OVERLAP:
                break
            # The span states a different figure of the same kind, not merely fewer.
            date_differs = bool(claim_dates - d) and bool(d - claim_dates)
            number_differs = bool(claim_numbers - n) and bool(n - claim_numbers)
            if (date_differs or number_differs) and not claim_facts <= everywhere:
                _decide(claim, "contradicted", ov, [span])
                return
        claim.evidence = [_quote(best)] if best_overlap >= TOPIC_OVERLAP else []
        return

    if best_overlap >= SUPPORT_OVERLAP and _negated(best.text) == negated:
        _decide(claim, "supported", best_overlap, [best])
    elif best_overlap >= TOPIC_OVERLAP:
        claim.evidence = [_quote(best)]


_NEGATION = re.compile(
    r"\b(?:not|no|never|none|nor|cannot|without|ne|pas|jamais|aucun|aucune|ni|sans)\b|\bn'|n't\b"
)


def _negated(text: str) -> bool:
    """Polarity only: a mismatch leaves the claim to a model instead of a word count."""
    return bool(_NEGATION.search(_fold(text).replace("’", "'")))


def _decide(claim: ClaimResult, verdict: Verdict, score: float, spans: list[Span]) -> None:
    claim.verdict = verdict
    claim.score = round(score, 4)
    claim.decided = True
    claim.evidence = [_quote(span) for span in spans]


def _quote(span: Span) -> Evidence:
    return Evidence(source_id=span.source_id, quote=span.text, start=span.start, end=span.end)


# ---------------------------------------------------------------------------
# NLI layer (rerank path)
# ---------------------------------------------------------------------------


def _normalise_scores(scores: list[float], *, logits: bool) -> list[float]:
    """Reranker logits (llama-server) -> sigmoid; bounded meanmaxsim kept as is.

    Chosen from the model's score contract, never from the observed values: a
    batch of logits can all fall inside [0, 1].
    """
    if logits:
        return [1.0 / (1.0 + math.exp(-s)) for s in scores]
    return scores


async def nli_check(
    claim: ClaimResult,
    spans: list[Span],
    *,
    profile: ModelProfile,
    http_client: httpx.AsyncClient,
    threshold: float,
    logits: bool = True,
) -> None:
    if not spans:
        return
    body = {"model": profile.model, "query": claim.text, "documents": [s.text for s in spans]}
    payload = await _post(http_client, profile, "rerank", body)
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        raise VerificationError("reranker returned no results")
    indexed: list[tuple[int, float]] = []
    for r in results:
        if not isinstance(r, dict) or not isinstance(r.get("index"), int):
            continue
        score = r.get("relevance_score", r.get("score"))
        if 0 <= r["index"] < len(spans) and isinstance(score, (int, float)):
            indexed.append((r["index"], float(score)))
    if not indexed:
        raise VerificationError("reranker results carry no index/relevance_score")
    normalised = _normalise_scores([score for _, score in indexed], logits=logits)
    best_index, best_score = max(
        zip((i for i, _ in indexed), normalised, strict=True), key=lambda item: item[1]
    )
    best_span = spans[best_index]
    claim.method = "nli"
    claim.score = round(best_score, 4)
    claim.evidence = [_quote(best_span)]
    if claim.verdict != "contradicted":
        # Relevance is not entailment: a figure the passage does not carry is
        # never "supported", however close the wording.
        claim_dates, claim_numbers = facts(claim.text)
        span_dates, span_numbers = facts(best_span.text)
        figures_hold = (claim_dates | claim_numbers) <= (span_dates | span_numbers)
        # Nor is a passage of opposite polarity: leave it to the judge.
        same_polarity = _negated(claim.text) == _negated(best_span.text)
        supported = best_score >= threshold and figures_hold and same_polarity
        claim.verdict = "supported" if supported else "unsupported"
        if not same_polarity:
            claim.decided = False
            return
    margin = abs(best_score - threshold)
    claim.decided = margin >= 0.2


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
        "evidence": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["verdict", "evidence", "confidence"],
    "additionalProperties": False,
}

_JUDGE_SYSTEM = (
    "You check whether a claim is backed by source passages. Answer only from the "
    "passages, never from general knowledge. verdict: 'supported' if the passages state "
    "the claim, 'contradicted' if they state something incompatible (a different number, "
    "date, name or fact), 'unsupported' otherwise. evidence: copy the exact sentence from "
    "the passages that decides it, or an empty string. confidence: 0 to 1."
)


async def llm_check(
    claim: ClaimResult,
    spans: list[Span],
    *,
    profile: ModelProfile,
    http_client: httpx.AsyncClient,
    sources: dict[str, str],
) -> None:
    passages = "\n".join(f"[{s.source_id}] {s.text}" for s in spans) or "(no passage)"
    style = profile.response_format_style
    if not is_generic_style(style):
        style = "openai_json_schema"
    response_format, extra = build_response_format(style, "claim_verdict", _JUDGE_SCHEMA)
    body: dict[str, Any] = {
        "model": profile.model,
        "messages": [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": f"Passages:\n{passages}\n\nClaim: {claim.text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }
    if response_format is not None:
        body["response_format"] = response_format
    completion = await _post(http_client, profile, "chat/completions", body)
    try:
        content = completion["choices"][0]["message"]["content"]
        verdict_payload = json.loads(_clean_content(content or ""))
    except (LookupError, TypeError, ValueError) as exc:
        raise VerificationError("judge model returned no parseable JSON verdict") from exc
    verdict = verdict_payload.get("verdict") if isinstance(verdict_payload, dict) else None
    if verdict not in ("supported", "contradicted", "unsupported"):
        raise VerificationError(f"judge model returned an unknown verdict {verdict!r}")
    try:
        confidence = float(verdict_payload.get("confidence") or 0.5)
    except (TypeError, ValueError):
        confidence = 0.5
    quote = str(verdict_payload.get("evidence") or "")
    anchored = anchor_quote(quote, sources, spans) if quote else None
    claim.method = "llm"
    claim.score = round(min(max(confidence, 0.0), 1.0), 4)
    claim.decided = True
    if anchored is None:
        # A decisive verdict needs a quote found in the sources; never keep an
        # earlier checker's evidence under the judge's verdict.
        claim.verdict = "unsupported"
        claim.evidence = []
        return
    claim.verdict = verdict
    claim.evidence = [anchored]


def anchor_quote(quote: str, sources: dict[str, str], spans: list[Span]) -> Evidence | None:
    """The quote as a verbatim source range, or the candidate span it best matches."""
    needle = quote.strip().strip("\"'«» ")
    if not needle:
        return None
    for sid, text in sources.items():
        at = text.find(needle)
        if at == -1:
            at = _fold(text).find(_fold(needle))
        if at != -1:
            end = at + len(needle)
            return Evidence(source_id=sid, quote=text[at:end], start=at, end=end)
    words = _content_words(needle)
    best = max(spans, key=lambda s: _overlap(words, _content_words(s.text)), default=None)
    if best is not None and _overlap(words, _content_words(best.text)) >= TOPIC_OVERLAP:
        return _quote(best)
    return None


async def _post(
    http_client: httpx.AsyncClient, profile: ModelProfile, path: str, body: dict[str, Any]
) -> Any:
    try:
        response = await http_client.post(
            f"{profile.base_url.rstrip('/')}/{path}",
            json=body,
            headers={"Authorization": f"Bearer {profile.api_key}"},
            timeout=profile.timeout_seconds,
        )
    except httpx.RequestError as exc:
        raise VerificationError(f"{profile.name} is unreachable: {exc}") from exc
    if response.status_code >= 400:
        raise VerificationError(
            f"{profile.name} returned {response.status_code}: {response.text[:300]}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise VerificationError(f"{profile.name} returned a non-JSON response") from exc


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


async def verify_answer(
    answer: str,
    sources: list[tuple[str, str]],
    *,
    method: Method = "auto",
    judge: ModelProfile | None = None,
    nli: ModelProfile | None = None,
    http_client: httpx.AsyncClient | None = None,
    nli_threshold: float = 0.5,
    nli_logits: bool = True,
) -> tuple[list[ClaimResult], list[str]]:
    """Claims with verdicts, plus warnings for escalations that failed under ``auto``."""
    claims = split_claims(answer)
    spans = source_spans(sources)
    source_text = dict(sources)
    for claim in claims:
        lexical_check(claim, spans)
    warnings: list[str] = []
    if method == "lexical":
        return claims, warnings

    semaphore = asyncio.Semaphore(LLM_CONCURRENCY)

    async def bounded(coro: Any) -> None:
        async with semaphore:
            try:
                await coro
            except VerificationError as exc:
                # Under auto a failed escalation keeps the cheaper verdict;
                # an explicitly requested checker must not fail silently.
                if method != "auto":
                    raise
                warnings.append(str(exc))

    if nli is not None and method in ("auto", "nli"):
        assert http_client is not None
        pending = [c for c in claims if method == "nli" or not c.decided]
        await asyncio.gather(
            *(
                bounded(nli_check(c, c.candidates[:NLI_TOP_K] or spans, profile=nli,
                                  http_client=http_client, threshold=nli_threshold,
                                  logits=nli_logits))
                for c in pending
            )
        )
    if judge is not None and method in ("auto", "llm"):
        assert http_client is not None
        pending = [c for c in claims if method == "llm" or not c.decided]
        await asyncio.gather(
            *(
                bounded(llm_check(c, c.candidates[:LLM_TOP_K], profile=judge,
                                  http_client=http_client, sources=source_text))
                for c in pending
            )
        )
    return claims, sorted(set(warnings))


def grounded_ratio(verdicts: Sequence[str]) -> float:
    if not verdicts:
        return 1.0
    return round(sum(v == "supported" for v in verdicts) / len(verdicts), 4)


# ---------------------------------------------------------------------------
# Extraction grounding (reuses extract/grounding.py)
# ---------------------------------------------------------------------------


@dataclass
class FieldGrounding:
    path: str
    value: Any
    grounded: bool
    confidence: float
    evidence: list[Evidence]


def verify_extraction(
    result: Any, source_text: str, *, match_threshold: float = DEFAULT_MATCH_THRESHOLD
) -> list[FieldGrounding]:
    lines: list[tuple[str, int, int]] = []
    offset = 0
    for raw in source_text.splitlines(keepends=True):
        stripped = raw.strip()
        if stripped:
            begin = offset + raw.index(stripped)
            lines.append((stripped, begin, begin + len(stripped)))
        offset += len(raw)
    blocks = [OCRBlock(id=f"L{i}", text=t, source="manual") for i, (t, _, _) in enumerate(lines)]
    by_id = {f"L{i}": line for i, line in enumerate(lines)}
    grounded = ground_evidence({"root": _wrap(result)}, blocks, match_threshold=match_threshold)
    fields: list[FieldGrounding] = []
    _collect(grounded.get("root"), "", by_id, source_text, fields)
    line_numbers = [(line, facts(line[0])[1]) for line in lines]
    for f in fields:
        if isinstance(f.value, (int, float)) and not isinstance(f.value, bool):
            _ground_number(f, line_numbers)
    return fields


def _ground_number(
    f: FieldGrounding, line_numbers: list[tuple[tuple[str, int, int], set[str]]]
) -> None:
    """Numbers ground by value, not by substring: 250 is not in "1 250,00"."""
    wanted = f"{float(f.value):.4f}".rstrip("0").rstrip(".")
    match = next((line for line, numbers in line_numbers if wanted in numbers), None)
    f.grounded = match is not None
    f.confidence = 1.0 if match else 0.0
    f.evidence = (
        [Evidence(source_id="source", quote=match[0], start=match[1], end=match[2])]
        if match
        else []
    )


def _wrap(node: Any) -> Any:
    if isinstance(node, dict):
        if _is_field(node):
            return dict(node)
        return {k: _wrap(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_wrap(v) for v in node]
    if node is None or isinstance(node, bool):
        return node
    return {"value": node, "_leaf": True}


_ENVELOPE_KEYS = frozenset({"value", "amount", "currency", "evidence_ids", "confidence"})


def _is_field(node: dict[str, Any]) -> bool:
    """A typed field envelope (TextField/MoneyField...), not a plain record with
    an ``amount`` key among other values."""
    value = node.get("value", node.get("amount"))
    return (
        value is not None
        and not isinstance(value, (dict, list))
        and set(node) <= _ENVELOPE_KEYS
    )


def _collect(
    node: Any,
    path: str,
    by_id: dict[str, tuple[str, int, int]],
    source_text: str,
    out: list[FieldGrounding],
) -> None:
    if isinstance(node, list):
        for i, item in enumerate(node):
            _collect(item, f"{path}[{i}]", by_id, source_text, out)
        return
    if not isinstance(node, dict):
        return
    value_of = node.get("value", node.get("amount"))
    if "evidence_ids" in node and not isinstance(value_of, (dict, list)):
        ids = [i for i in node["evidence_ids"] if i in by_id]
        evidence: list[Evidence] = []
        if ids:
            start, end = by_id[ids[0]][1], by_id[ids[-1]][2]
            quote = source_text[start:end]
            evidence = [Evidence(source_id="source", quote=quote, start=start, end=end)]
        out.append(
            FieldGrounding(
                path=path,
                value=value_of,
                grounded=bool(ids),
                confidence=float(node.get("confidence") or 0.0),
                evidence=evidence,
            )
        )
        return
    for key, value in node.items():
        # Grounding also tags a plain record that has an ``amount`` child with
        # record-level evidence_ids/confidence: those are not fields.
        record_tag = key in ("evidence_ids", "confidence") and not isinstance(value, dict)
        if key == "_leaf" or record_tag:
            continue
        _collect(value, f"{path}.{key}" if path else key, by_id, source_text, out)
