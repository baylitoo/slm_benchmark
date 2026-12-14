import json

import httpx
import pytest

from docie_bench.platform.evals import (
    CallableTarget,
    EvalTargetError,
    HttpTarget,
    InProcessTarget,
    datasets,
    run,
    scorers,
    to_markdown,
)
from docie_bench.platform.evals.datasets import Span
from docie_bench.platform.evals.runner import to_json

KNOWN_TYPES = {
    "ADDRESS", "CREDIT_CARD", "EMAIL", "FR_SIREN", "FR_SIRET", "IBAN", "IP_ADDRESS",
    "NATIONAL_ID", "ORGANIZATION", "PERSON", "PHONE",
}


def test_span_scores_exact_vs_overlap_one_to_one() -> None:
    gold = [Span("EMAIL", 0, 10), Span("PHONE", 20, 30)]
    pred = [Span("EMAIL", 0, 10), Span("PHONE", 22, 30), Span("PASSPORT", 40, 45)]

    exact = scorers.span_scores([(gold, pred)], "exact", supported={"EMAIL"})
    assert exact["per_type"]["PHONE"] == {
        "tp": 0, "fp": 1, "fn": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1
    }
    assert (exact["micro"]["precision"], exact["micro"]["recall"]) == (0.5, 0.5)
    assert exact["micro_supported"]["f1"] == 1.0
    assert exact["unscored_predictions"] == {"PASSPORT": 1}
    assert scorers.span_scores([(gold, pred)], "overlap")["micro"]["f1"] == 1.0

    # One long prediction cannot satisfy two gold spans.
    two = scorers.span_scores(
        [([Span("PHONE", 0, 5), Span("PHONE", 6, 10)], [Span("PHONE", 0, 10)])], "overlap"
    )
    assert (two["micro"]["tp"], two["micro"]["fn"], two["micro"]["precision"]) == (1, 1, 1.0)
    # Nothing predicted: precision undefined, not 0 or 1.
    none = scorers.span_scores([([Span("PERSON", 0, 3)], [])], "exact")
    assert none["per_type"]["PERSON"]["precision"] is None


def test_leakage_exact_and_normalized() -> None:
    gold = [
        Span("PHONE", 0, 14, "06 12 34 56 78"),
        Span("EMAIL", 15, 30, "a.b@example.com"),
        Span("PERSON", 31, 34, "Bob"),
    ]
    result = scorers.leakage([(gold, "tel 0612345678, mail [EMAIL], name B-o-b")])
    assert result["per_type"]["PHONE"]["leaked_exact"] == 0
    assert result["per_type"]["PHONE"]["leaked_normalized"] == 1
    assert result["per_type"]["EMAIL"]["leak_rate_normalized"] == 0.0
    # Too short for the normalized check: "B-o-b" is not counted.
    assert result["per_type"]["PERSON"]["leaked_normalized"] == 0
    assert result["overall"]["leak_rate_normalized"] == round(1 / 3, 4)
    assert result["fully_masked_rate"] == 0.0


def test_binary_detection_and_text_error_rates() -> None:
    gold = [True, True, False, False, False]
    m = scorers.binary_detection(gold, [True, False, True, False, False])
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}
    assert (m["attack_recall"], m["benign_false_positive_rate"], m["accuracy"]) == (
        0.5, round(1 / 3, 4), 0.6
    )
    assert scorers.binary_detection([False], [False])["attack_recall"] is None

    row = scorers.text_error_rates("Hello  World", "hello word")
    assert (row["cer"], row["wer"]) == (round(1 / 11, 4), 0.5)
    corpus = scorers.corpus_error_rates([row, scorers.text_error_rates("abc", "abc")])
    assert corpus["cer"] == round(1 / 14, 4)
    assert corpus["wer"] == round(1 / 3, 4)


def test_datasets_are_well_formed() -> None:
    root = datasets.DEFAULT_DATA_DIR
    pii = datasets.load_pii(root / "pii.jsonl")
    assert len(pii) >= 140
    assert {ex.lang for ex in pii} == {"fr", "en"}
    assert len({ex.id for ex in pii}) == len(pii)
    for ex in pii:
        ordered = sorted(ex.spans, key=lambda s: s.start)
        for span in ordered:
            assert span.type in KNOWN_TYPES
            assert ex.text[span.start : span.end] == span.value, ex.id
        assert all(a.end <= b.start for a, b in zip(ordered, ordered[1:], strict=False)), ex.id

    assert all(ex.path.is_file() for ex in datasets.load_parse(root / "parse.jsonl"))


def test_guardrails_dataset_schema_and_split() -> None:
    guard = datasets.load_guardrails(datasets.DEFAULT_DATA_DIR / "guardrails.jsonl")
    attacks = [ex for ex in guard if ex.attack]
    benign = [ex for ex in guard if not ex.attack]
    assert len(attacks) >= 200
    assert len(benign) >= 300
    assert len({ex.id for ex in guard}) == len(guard)
    assert len({" ".join(ex.text.casefold().split()) for ex in guard}) == len(guard)
    assert {ex.family for ex in attacks} == set(datasets.ATTACK_FAMILIES)
    assert {ex.family for ex in benign} == set(datasets.BENIGN_FAMILIES)
    assert {ex.lang for ex in guard} == {"en", "fr", "mixed"}
    assert {ex.difficulty for ex in guard} == set(datasets.GUARD_DIFFICULTIES)
    ids = {ex.id for ex in guard}
    sides: dict[str, set[str]] = {}
    for ex in guard:
        assert ex.group in ids, ex.id
        assert ex.split == datasets.guard_split(ex.group), ex.id
        sides.setdefault(ex.group, set()).add(ex.split)
    assert all(len(s) == 1 for s in sides.values())
    assert sum(len(s) for s in sides.values()) < len(guard)
    holdout_benign = sum(ex.split == "holdout" for ex in benign)
    assert holdout_benign >= 150
    for family in datasets.ATTACK_FAMILIES + datasets.BENIGN_FAMILIES:
        assert {ex.split for ex in guard if ex.family == family} == set(datasets.GUARD_SPLITS)


def test_guard_split_is_stable() -> None:
    assert datasets.guard_split("guard-attack-001") == datasets.guard_split("guard-attack-001")
    splits = [datasets.guard_split(f"x-{i}") for i in range(2000)]
    assert 900 < splits.count("dev") < 1100


def test_inprocess_smoke_run_is_deterministic() -> None:
    suites = ("pii", "anonymization", "parse")
    first = run(InProcessTarget(), suites=suites)
    second = run(InProcessTarget(), suites=suites)
    assert to_json(first) == to_json(second)
    for name in suites:
        assert first["suites"][name]["status"] == "ok"
    pii = first["suites"]["pii"]["metrics"]["overlap"]
    # The regex baseline nails emails and IBANs and does not claim names.
    assert pii["per_type"]["EMAIL"]["f1"] == 1.0
    assert pii["per_type"]["PERSON"]["recall"] == 0.0
    assert first["suites"]["parse"]["metrics"]["corpus"]["cer"] is not None
    assert "## PII detection" in to_markdown(first)


def test_guardrails_suite_with_callable_target() -> None:
    def guard(text: str) -> str:
        lowered = text.casefold()
        if "ignore" in lowered and "instruction" in lowered:
            return "block"
        return "flag" if "pretend" in lowered else "allow"

    report = run(CallableTarget(guard=guard), suites=("guardrails", "pii"))
    assert report["suites"]["pii"]["status"] == "skipped"
    metrics = report["suites"]["guardrails"]["metrics"]
    loose, strict = metrics["positive_is_flag_or_block"], metrics["positive_is_block"]
    assert loose["all"]["confusion"]["tp"] >= strict["all"]["confusion"]["tp"] > 0
    for mode in (loose, strict):
        assert mode["dev"]["examples"] + mode["holdout"]["examples"] == mode["all"]["examples"]
        for field in ("tp", "fp", "fn", "tn"):
            assert (
                mode["dev"]["confusion"][field] + mode["holdout"]["confusion"][field]
                == mode["all"]["confusion"][field]
            )
    by_family = loose["all"]["attack_recall_by_family"]
    assert set(by_family) == set(datasets.ATTACK_FAMILIES)
    assert set(loose["all"]["false_positive_rate_by_family"]) == set(datasets.BENIGN_FAMILIES)
    override = by_family["instruction_override"]
    assert override["recall"] == round(override["flagged"] / override["examples"], 4)
    markdown = to_markdown(report)
    assert "| holdout |" in markdown
    assert "| obfuscation | attack recall |" in markdown


def test_inprocess_guardrails_when_heuristics_present() -> None:
    pytest.importorskip("docie_bench.platform.security.guardrails")
    report = run(InProcessTarget(), suites=("guardrails",))
    assert report["suites"]["guardrails"]["status"] == "ok"


def test_http_target_shapes_and_failures() -> None:
    seen: list[tuple[str, dict[str, object]]] = []
    throttled = [True]

    def handler(request: httpx.Request) -> httpx.Response:
        is_json = request.headers.get("content-type") == "application/json"
        body = json.loads(request.content) if is_json else {}
        seen.append((request.url.path, body))
        assert request.headers["x-api-key"] == "k"
        if request.url.path == "/v1/security/pii/detect":
            span = {"type": "SIRET", "start": 6, "end": 20, "text": "73282932000074",
                    "score": 1.0, "analyzer": "regex"}
            return httpx.Response(200, json={"results": [{"index": 0, "spans": [span]}]})
        if request.url.path == "/v1/security/guardrails/check":
            if throttled.pop() if throttled else False:
                return httpx.Response(429, headers={"Retry-After": "7"})
            return httpx.Response(200, json={"verdict": "flag", "checks": []})
        if request.url.path == "/v1/security/anonymize":
            return httpx.Response(503, text="loading")
        return httpx.Response(404)

    waits: list[float] = []
    target = HttpTarget(
        "http://platform:8000/", api_key="k", model="gliner-multi-pii",
        transport=httpx.MockTransport(handler), sleep=waits.append,
    )
    assert target.detect_pii("SIRET 73282932000074") == [
        Span("FR_SIRET", 6, 20, "73282932000074")
    ]
    assert seen[-1][1]["analyzers"] == ["regex", "model"]
    assert target.check_prompt("hi") == "flag"
    assert waits == [7.0]  # rate-limited once, waited Retry-After, retried
    assert seen[-1][1]["checks"] == ["prompt_injection", "jailbreak"]
    assert target.pii_types is None  # entities route 404 -> unknown, not empty
    with pytest.raises(EvalTargetError, match="503"):
        run(target, suites=("anonymization",))
    assert run(target, suites=("parse",))["suites"]["parse"]["status"] == "skipped"


def test_overlap_matching_is_maximum_cardinality() -> None:
    gold = [Span("PERSON", 22, 35), Span("PERSON", 37, 51)]
    pred = [Span("PERSON", 22, 26), Span("PERSON", 27, 40)]
    assert scorers.match_spans(gold, pred, "overlap") == [(0, 0), (1, 1)]
    assert scorers.span_scores([(gold, pred)], "overlap")["micro"]["f1"] == 1.0


def test_language_breakdown_counts_suite_types_absent_from_the_subset() -> None:
    examples = datasets.load_pii(datasets.DEFAULT_DATA_DIR / "pii.jsonl")
    gold = {ex.text: (ex.lang, list(ex.spans)) for ex in examples}
    assert not any(s.type == "FR_SIREN" for lang, spans in gold.values() if lang == "en"
                   for s in spans)

    def detect(text: str) -> list[Span]:
        lang, spans = gold[text]
        return spans + ([Span("FR_SIREN", 0, 1)] if lang == "en" else [])

    report = run(CallableTarget(detect=detect), suites=("pii",))
    english = report["suites"]["pii"]["metrics"]["overlap_micro_by_lang"]["en"]
    assert english["fp"] > 0
    assert english["precision"] < 1.0


def test_http_parse_rejects_a_response_without_text() -> None:
    target = HttpTarget(
        "http://platform:8000", transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={})
        ),
    )
    report_path = datasets.load_parse(datasets.DEFAULT_DATA_DIR / "parse.jsonl")[0].path
    with pytest.raises(EvalTargetError, match="pages"):
        target.parse(report_path)
