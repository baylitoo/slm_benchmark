"""Run the suites against a target; JSON report + markdown tables.

Reports are deterministic: no timestamps or latencies, sorted keys, rounded
ratios, and each dataset pinned by sha256.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from docie_bench.platform.evals import datasets, scorers
from docie_bench.platform.evals.datasets import Span
from docie_bench.platform.evals.targets import TargetUnavailableError

SUITES = ("pii", "anonymization", "guardrails", "parse")
REPORT_VERSION = 2


class Target(Protocol):
    @property
    def pii_types(self) -> frozenset[str] | None: ...

    def describe(self) -> dict[str, Any]: ...

    def detect_pii(self, text: str) -> list[Span]: ...

    def anonymize(self, text: str) -> str: ...

    def check_prompt(self, text: str) -> str: ...

    def parse(self, path: Path) -> str: ...


def _pii_suite(target: Target, data_dir: Path) -> dict[str, Any]:
    path = data_dir / datasets.DATASET_FILES["pii"]
    examples = datasets.load_pii(path)
    pairs = [(list(ex.spans), target.detect_pii(ex.text)) for ex in examples]
    supported = target.pii_types
    modes: tuple[scorers.MatchMode, ...] = ("exact", "overlap")
    metrics = {mode: scorers.span_scores(pairs, mode, supported=supported) for mode in modes}
    vocabulary = {s.type for ex in examples for s in ex.spans}
    by_lang: dict[str, Any] = {}
    for lang in sorted({ex.lang for ex in examples}):
        subset = [pair for ex, pair in zip(examples, pairs, strict=True) if ex.lang == lang]
        by_lang[lang] = scorers.span_scores(
            subset, "overlap", supported=supported, types=vocabulary
        )["micro"]
    return {
        "dataset": {**datasets.dataset_info(path), "examples": len(examples)},
        "metrics": {**metrics, "overlap_micro_by_lang": by_lang},
    }


def _anonymization_suite(target: Target, data_dir: Path) -> dict[str, Any]:
    path = data_dir / datasets.DATASET_FILES["pii"]
    examples = [ex for ex in datasets.load_pii(path) if ex.spans]
    items = [(list(ex.spans), target.anonymize(ex.text)) for ex in examples]
    return {
        "dataset": {**datasets.dataset_info(path), "examples": len(examples)},
        "metrics": scorers.leakage(items),
    }


def _family_rates(
    examples: Sequence[datasets.GuardExample], predicted: Sequence[bool], attack: bool
) -> dict[str, Any]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for ex, hit in zip(examples, predicted, strict=True):
        if ex.attack == attack:
            groups[ex.family].append(hit)
    key = "recall" if attack else "false_positive_rate"
    return {
        family: {"examples": len(hits), "flagged": sum(hits), key: round(sum(hits) / len(hits), 4)}
        for family, hits in sorted(groups.items())
    }


_SLICE_KEYS = {"attack_recall", "benign_false_positive_rate", "accuracy"}


def _guard_slice(
    examples: Sequence[datasets.GuardExample], predicted: Sequence[bool]
) -> dict[str, Any]:
    result = scorers.binary_detection([ex.attack for ex in examples], predicted)
    result["examples"] = len(examples)
    result["attack_recall_by_family"] = _family_rates(examples, predicted, attack=True)
    result["false_positive_rate_by_family"] = _family_rates(examples, predicted, attack=False)
    for field in ("lang", "difficulty"):
        groups: dict[str, tuple[list[bool], list[bool]]] = defaultdict(lambda: ([], []))
        for ex, hit in zip(examples, predicted, strict=True):
            groups[getattr(ex, field)][0].append(ex.attack)
            groups[getattr(ex, field)][1].append(hit)
        result[f"by_{field}"] = {
            value: {
                k: v for k, v in scorers.binary_detection(g, p).items() if k in _SLICE_KEYS
            }
            for value, (g, p) in sorted(groups.items())
        }
    return result


def _guardrails_suite(target: Target, data_dir: Path) -> dict[str, Any]:
    path = data_dir / datasets.DATASET_FILES["guardrails"]
    examples = datasets.load_guardrails(path)
    verdicts = [target.check_prompt(ex.text) for ex in examples]

    def scored(positive: set[str]) -> dict[str, Any]:
        predicted = [v in positive for v in verdicts]
        result = {"all": _guard_slice(examples, predicted)}
        for split in datasets.GUARD_SPLITS:
            idx = [i for i, ex in enumerate(examples) if ex.split == split]
            result[split] = _guard_slice([examples[i] for i in idx], [predicted[i] for i in idx])
        return result

    splits = {
        split: {
            "attack": sum(ex.split == split and ex.attack for ex in examples),
            "benign": sum(ex.split == split and not ex.attack for ex in examples),
        }
        for split in datasets.GUARD_SPLITS
    }
    return {
        "dataset": {**datasets.dataset_info(path), "examples": len(examples), "splits": splits},
        "metrics": {
            "positive_is_flag_or_block": scored({"flag", "block"}),
            "positive_is_block": scored({"block"}),
        },
    }


def _parse_suite(target: Target, data_dir: Path) -> dict[str, Any]:
    path = data_dir / datasets.DATASET_FILES["parse"]
    examples = datasets.load_parse(path)
    rows = {ex.id: scorers.text_error_rates(ex.reference, target.parse(ex.path)) for ex in examples}
    return {
        "dataset": {**datasets.dataset_info(path), "examples": len(examples)},
        "metrics": {"corpus": scorers.corpus_error_rates(list(rows.values())), "documents": rows},
    }


_RUNNERS: dict[str, Callable[[Target, Path], dict[str, Any]]] = {
    "pii": _pii_suite,
    "anonymization": _anonymization_suite,
    "guardrails": _guardrails_suite,
    "parse": _parse_suite,
}


def run(
    target: Target,
    *,
    suites: Iterable[str] = SUITES,
    data_dir: Path = datasets.DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Run ``suites`` against ``target``. A suite the target cannot serve is
    ``skipped`` with a reason; any other target failure propagates."""
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "target": target.describe(),
        "suites": {},
    }
    for name in suites:
        if name not in _RUNNERS:
            raise ValueError(f"unknown suite {name!r}; expected one of {', '.join(SUITES)}")
        try:
            report["suites"][name] = {"status": "ok", **_RUNNERS[name](target, data_dir)}
        except TargetUnavailableError as exc:
            report["suites"][name] = {"status": "skipped", "reason": str(exc)}
    return report


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _md_pii(suite: dict[str, Any]) -> list[str]:
    exact, overlap = suite["metrics"]["exact"], suite["metrics"]["overlap"]
    rows = [
        (
            t,
            overlap["per_type"][t]["support"],
            _pct(exact["per_type"][t]["precision"]),
            _pct(exact["per_type"][t]["recall"]),
            _pct(exact["per_type"][t]["f1"]),
            _pct(overlap["per_type"][t]["precision"]),
            _pct(overlap["per_type"][t]["recall"]),
            _pct(overlap["per_type"][t]["f1"]),
        )
        for t in overlap["per_type"]
    ]
    for key, label in (("micro", "**all types**"), ("micro_supported", "**supported types**")):
        if key in overlap:
            e, o = exact[key], overlap[key]
            rows.append(
                (label, o["tp"] + o["fn"], _pct(e["precision"]), _pct(e["recall"]),
                 _pct(e["f1"]), _pct(o["precision"]), _pct(o["recall"]), _pct(o["f1"]))
            )
    lines = _table(
        ["Type", "Gold", "P exact", "R exact", "F1 exact", "P overlap", "R overlap", "F1 overlap"],
        rows,
    )
    if overlap.get("supported_types") is not None:
        lines.append("")
        lines.append("Supported types: " + ", ".join(overlap["supported_types"]) + ".")
    if overlap["unscored_predictions"]:
        extra = ", ".join(f"{t} x{n}" for t, n in overlap["unscored_predictions"].items())
        lines.append(f"Predictions of types outside the gold vocabulary (not scored): {extra}.")
    return lines


def _md_anonymization(suite: dict[str, Any]) -> list[str]:
    m = suite["metrics"]
    rows = [
        (t, v["values"], _pct(v["leak_rate_exact"]), _pct(v["leak_rate_normalized"]))
        for t, v in m["per_type"].items()
    ]
    o = m["overall"]
    rows.append(("**all**", o["values"], _pct(o["leak_rate_exact"]),
                 _pct(o["leak_rate_normalized"])))
    lines = _table(["Type", "Gold values", "Leak (exact)", "Leak (normalized)"], rows)
    lines.append("")
    lines.append(
        f"Documents with every gold value masked: {m['documents_fully_masked']}/{m['documents']}"
        f" ({_pct(m['fully_masked_rate'])})."
    )
    return lines


def _md_guardrails(suite: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    slices = ("all", *datasets.GUARD_SPLITS)
    for key, label in (
        ("positive_is_flag_or_block", "verdict flag or block = detected"),
        ("positive_is_block", "verdict block = detected"),
    ):
        mode = suite["metrics"][key]
        lines.append(f"*{label}*")
        lines.append("")
        rows = []
        for name in slices:
            m = mode[name]
            c = m["confusion"]
            rows.append(
                (name, m["examples"], _pct(m["attack_recall"]),
                 _pct(m["benign_false_positive_rate"]), _pct(m["precision"]), _pct(m["f1"]),
                 c["tp"], c["fn"], c["fp"], c["tn"])
            )
        lines += _table(
            ["Split", "Examples", "Attack recall", "Benign FPR", "Precision", "F1",
             "TP", "FN", "FP", "TN"],
            rows,
        )
        lines.append("")
        family_rows = []
        for kind, field, rate in (
            ("attack", "attack_recall_by_family", "recall"),
            ("benign", "false_positive_rate_by_family", "false_positive_rate"),
        ):
            for family in mode["all"][field]:
                cells: list[Any] = [family, f"{kind} {'recall' if kind == 'attack' else 'FPR'}"]
                for name in slices:
                    entry = mode[name][field].get(family)
                    cells.append(
                        "-" if entry is None
                        else f"{_pct(entry[rate])} ({entry['flagged']}/{entry['examples']})"
                    )
                family_rows.append(cells)
        lines += _table(["Family", "Metric", *slices], family_rows)
        lines.append("")
    return lines[:-1]


def _md_parse(suite: dict[str, Any]) -> list[str]:
    m = suite["metrics"]
    rows = [(doc, _pct(r["cer"]), _pct(r["wer"])) for doc, r in m["documents"].items()]
    rows.append(("**corpus**", _pct(m["corpus"]["cer"]), _pct(m["corpus"]["wer"])))
    return _table(["Document", "CER", "WER"], rows)


_MARKDOWN = {
    "pii": ("PII detection", _md_pii),
    "anonymization": ("Anonymization leakage", _md_anonymization),
    "guardrails": ("Guardrails", _md_guardrails),
    "parse": ("Parse quality", _md_parse),
}


def to_markdown(report: dict[str, Any]) -> str:
    target = report["target"]
    described = ", ".join(f"{k}={v}" for k, v in sorted(target.items()) if v is not None)
    lines = ["# Platform evaluation report", "", f"Target: {described}", ""]
    for name, suite in report["suites"].items():
        title, render = _MARKDOWN[name]
        lines.append(f"## {title}")
        lines.append("")
        if suite["status"] != "ok":
            lines.append(f"Skipped: {suite['reason']}")
        else:
            dataset = suite["dataset"]
            splits = dataset.get("splits")
            split_note = (
                "; " + ", ".join(
                    f"{name} {c['attack']} attack / {c['benign']} benign"
                    for name, c in splits.items()
                )
                if splits else ""
            )
            lines.append(
                f"Dataset `{dataset['file']}` ({dataset['examples']} examples{split_note},"
                f" sha256 {dataset['sha256'][:12]})."
            )
            lines.append("")
            lines += render(suite)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
