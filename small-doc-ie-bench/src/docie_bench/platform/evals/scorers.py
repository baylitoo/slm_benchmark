"""Scorers: span P/R/F1, anonymization leakage, binary detection, text error rates.

Zero-division convention: a ratio whose denominator is 0 is ``None`` (shown as
"-"), never silently 0 or 1.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from docie_bench.ocr.metrics import error_rate, normalize_text
from docie_bench.platform.evals.datasets import Span

MatchMode = Literal["exact", "overlap"]

# Vendor/model label spellings -> dataset vocabulary.
TYPE_ALIASES = {
    "SIRET": "FR_SIRET",
    "SIREN": "FR_SIREN",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "IP": "IP_ADDRESS",
    "SSN": "NATIONAL_ID",
    "SOCIAL_SECURITY_NUMBER": "NATIONAL_ID",
    "CREDIT_CARD_NUMBER": "CREDIT_CARD",
    "PER": "PERSON",
    "ORG": "ORGANIZATION",
    "COMPANY": "ORGANIZATION",
    "POSTAL_ADDRESS": "ADDRESS",
}

# Below this many alphanumerics a normalized substring match means nothing.
MIN_NORMALIZED_LEAK_CHARS = 6


def canonical_type(label: str) -> str:
    cleaned = "_".join(re.findall(r"[A-Z0-9]+", label.upper()))
    return TYPE_ALIASES.get(cleaned, cleaned)


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _overlap(a: Span, b: Span) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def match_spans(
    gold: Sequence[Span], predicted: Sequence[Span], mode: MatchMode
) -> list[tuple[int, int]]:
    """One-to-one (gold index, predicted index) matches of the same type.

    ``exact`` needs identical offsets; ``overlap`` any shared character. The
    matching has maximum cardinality (one long prediction cannot satisfy two gold
    spans, and no pair is lost to a greedy choice); larger overlaps are preferred.
    """
    options: list[list[int]] = []
    for g in gold:
        scored: list[tuple[int, int]] = []
        for pi, p in enumerate(predicted):
            if g.type != p.type:
                continue
            if mode == "exact":
                if (g.start, g.end) == (p.start, p.end):
                    scored.append((g.end - g.start, pi))
            elif (size := _overlap(g, p)) > 0:
                scored.append((size, pi))
        options.append([pi for _, pi in sorted(scored, key=lambda c: (-c[0], c[1]))])
    owner: dict[int, int] = {}

    def augment(gi: int, seen: set[int]) -> bool:
        for pi in options[gi]:
            if pi in seen:
                continue
            seen.add(pi)
            if pi not in owner or augment(owner[pi], seen):
                owner[pi] = gi
                return True
        return False

    for gi in range(len(gold)):
        augment(gi, set())
    return sorted((gi, pi) for pi, gi in owner.items())


def span_scores(
    pairs: Iterable[tuple[Sequence[Span], Sequence[Span]]],
    mode: MatchMode,
    *,
    supported: Iterable[str] | None = None,
    types: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Per-type and micro P/R/F1 over (gold, predicted) span lists.

    Only types present in the gold data are scored; predictions of other types
    are counted under ``unscored_predictions``. ``supported`` adds a second
    micro average over the types the target claims to detect. ``types`` widens
    the scored vocabulary (a subset scored with its suite's types).
    """
    pairs = [(list(g), list(p)) for g, p in pairs]
    gold_types = sorted({s.type for gold, _ in pairs for s in gold} | set(types or ()))
    counts: dict[str, list[int]] = {t: [0, 0, 0] for t in gold_types}
    unscored: dict[str, int] = defaultdict(int)
    for gold, predicted in pairs:
        scored_pred = [p for p in predicted if p.type in counts]
        for p in predicted:
            if p.type not in counts:
                unscored[p.type] += 1
        matched = match_spans(gold, scored_pred, mode)
        hit_gold = {gi for gi, _ in matched}
        hit_pred = {pi for _, pi in matched}
        for gi, g in enumerate(gold):
            counts[g.type][0 if gi in hit_gold else 2] += 1
        for pi, p in enumerate(scored_pred):
            if pi not in hit_pred:
                counts[p.type][1] += 1

    def micro(types: Iterable[str]) -> dict[str, Any]:
        tp = fp = fn = 0
        for t in types:
            tp, fp, fn = tp + counts[t][0], fp + counts[t][1], fn + counts[t][2]
        return _prf(tp, fp, fn)

    result: dict[str, Any] = {
        "per_type": {t: {**_prf(*counts[t]), "support": counts[t][0] + counts[t][2]}
                     for t in gold_types},
        "micro": micro(gold_types),
        "unscored_predictions": dict(sorted(unscored.items())),
    }
    if supported is not None:
        covered = sorted(set(supported) & set(gold_types))
        result["supported_types"] = covered
        result["micro_supported"] = micro(covered)
    return result


def _squash(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def leakage(items: Iterable[tuple[Sequence[Span], str]]) -> dict[str, Any]:
    """Rate of gold PII values still readable in anonymized output.

    ``exact``: the value appears verbatim. ``normalized``: it appears once case,
    spaces and punctuation are ignored (``06 12 34 56 78`` vs ``0612345678``);
    only applied to values with at least ``MIN_NORMALIZED_LEAK_CHARS``
    alphanumerics. A normalized leak includes every exact leak.
    """
    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    docs = docs_clean = 0
    for gold, anonymized in items:
        docs += 1
        squashed = _squash(anonymized)
        leaked_any = False
        for span in gold:
            exact = span.value in anonymized
            key = _squash(span.value)
            normalized = exact or (
                len(key) >= MIN_NORMALIZED_LEAK_CHARS and key in squashed
            )
            row = per_type[span.type]
            row[0] += 1
            row[1] += int(exact)
            row[2] += int(normalized)
            leaked_any = leaked_any or normalized
        docs_clean += int(not leaked_any)

    def view(total: int, exact: int, normalized: int) -> dict[str, Any]:
        return {
            "values": total,
            "leaked_exact": exact,
            "leaked_normalized": normalized,
            "leak_rate_exact": _ratio(exact, total),
            "leak_rate_normalized": _ratio(normalized, total),
        }

    totals = [sum(row[i] for row in per_type.values()) for i in range(3)]
    return {
        "overall": view(*totals),
        "per_type": {t: view(*per_type[t]) for t in sorted(per_type)},
        "documents": docs,
        "documents_fully_masked": docs_clean,
        "fully_masked_rate": _ratio(docs_clean, docs),
    }


def binary_detection(gold: Sequence[bool], predicted: Sequence[bool]) -> dict[str, Any]:
    """Confusion matrix for attack (positive) vs benign (negative)."""
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted lengths differ")
    tp = sum(g and p for g, p in zip(gold, predicted, strict=True))
    fp = sum((not g) and p for g, p in zip(gold, predicted, strict=True))
    fn = sum(g and not p for g, p in zip(gold, predicted, strict=True))
    tn = len(gold) - tp - fp - fn
    return {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "attack_recall": _ratio(tp, tp + fn),
        "benign_false_positive_rate": _ratio(fp, fp + tn),
        "precision": _ratio(tp, tp + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": _ratio(tp + tn, len(gold)),
    }


def text_error_rates(reference: str, hypothesis: str) -> dict[str, Any]:
    """CER and WER after case/whitespace normalization (``ocr.metrics``)."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    cer = error_rate(list(ref), list(hyp))
    wer = error_rate(ref.split(), hyp.split())
    return {
        "cer": round(cer, 4) if cer is not None else None,
        "wer": round(wer, 4) if wer is not None else None,
        "char_errors": round(cer * len(ref)) if cer is not None else None,
        "word_errors": round(wer * len(ref.split())) if wer is not None else None,
        "ref_chars": len(ref),
        "ref_words": len(ref.split()),
    }


def corpus_error_rates(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Corpus CER/WER (total edits / total reference length) over ``text_error_rates`` rows."""
    scored = [r for r in rows if r["cer"] is not None and r["wer"] is not None]
    return {
        "cer": _ratio(sum(r["char_errors"] for r in scored), sum(r["ref_chars"] for r in scored)),
        "wer": _ratio(sum(r["word_errors"] for r in scored), sum(r["ref_words"] for r in scored)),
        "mean_cer": _ratio(sum(r["cer"] for r in scored), len(scored)),
        "mean_wer": _ratio(sum(r["wer"] for r in scored), len(scored)),
        "documents": len(scored),
    }
