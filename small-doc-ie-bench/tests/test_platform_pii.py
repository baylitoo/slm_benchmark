from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import detection, pii_api
from docie_bench.platform.security.detection import PiiSpan, detect, detect_regex, merge_spans
from docie_bench.serving.runtime import RuntimeKind

TEXT = (
    "Facture ACME SAS, SIRET 732 829 320 00074. "
    "Contact: Marie Dupont, marie.dupont@acme.fr, tel 06 12 34 56 78."
)


def _span(kind: str, start: int, end: int, score: float, analyzer: str = "regex") -> PiiSpan:
    return PiiSpan(
        type=kind, start=start, end=end, text="x" * (end - start), score=score,
        analyzer=analyzer,  # type: ignore[arg-type]
    )


def test_merge_prefers_higher_score_then_longer_span_and_is_deterministic() -> None:
    spans = [
        _span("PERSON", 0, 10, 0.6, "model"),
        _span("EMAIL", 5, 20, 1.0),
        _span("PHONE", 30, 40, 0.9, "model"),
        _span("PHONE", 30, 44, 0.9),
        _span("ADDRESS", 50, 60, 0.8, "model"),
    ]
    merged = merge_spans(spans)
    assert [(s.type, s.start, s.end, s.analyzer) for s in merged] == [
        ("EMAIL", 5, 20, "regex"),
        ("PHONE", 30, 44, "regex"),
        ("ADDRESS", 50, 60, "model"),
    ]
    assert merge_spans(reversed(spans)) == merged


def test_siret_wins_over_card_even_when_only_cards_are_requested() -> None:
    assert [s.type for s in detect_regex(TEXT)] == ["FR_SIRET", "EMAIL", "PHONE"]
    assert detect_regex(TEXT, ["CREDIT_CARD"]) == []


def _guard_transport(calls: list[dict[str, object]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        text = body["messages"][-1]["content"]
        name = "Marie Dupont"
        start = text.find(name)
        payload = {
            "entities": [
                {
                    "type": "person",
                    "value": name,
                    "start": start,
                    "end": start + len(name),
                    "score": 0.93,
                },
                {"type": "phone number", "value": "06 12 34 56 78", "score": 0.71},
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
                "docie_encoder": payload,
            },
        )

    return httpx.MockTransport(handler)


def _client(monkeypatch, calls: list[dict[str, object]]) -> TestClient:  # type: ignore[no-untyped-def]
    guard = ModelProfile(
        name="gliner-multi-pii",
        base_url="http://encoder:8090/v1",
        api_key="x",
        model="gliner-multi-pii",
    )
    monkeypatch.setattr(detection, "resolve_guard", lambda selector: guard)
    app = FastAPI()
    app.include_router(pii_api.router)
    app.dependency_overrides[pii_api.guard_transport] = lambda: _guard_transport(calls)
    return TestClient(app)


def test_detect_merges_regex_and_model_spans_with_scores(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[dict[str, object]] = []
    client = _client(monkeypatch, calls)
    response = client.post(
        "/v1/security/pii/detect",
        json={
            "texts": [TEXT],
            "analyzers": ["regex", "model"],
            "model": "gliner-multi-pii",
            "min_score": 0.5,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    spans = body["results"][0]["spans"]
    assert [(s["type"], s["analyzer"], s["score"]) for s in spans] == [
        ("FR_SIRET", "regex", 1.0),
        ("PERSON", "model", 0.93),
        ("EMAIL", "regex", 1.0),
        ("PHONE", "regex", 1.0),
    ]
    assert body["counts"] == {"EMAIL": 1, "FR_SIRET": 1, "PERSON": 1, "PHONE": 1}
    assert body["model"] == "gliner-multi-pii"
    assert calls[0]["threshold"] == 0.5
    assert "person" in calls[0]["labels"]  # type: ignore[operator]


def test_detect_validates_input_and_guard_failure_is_502(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client = _client(monkeypatch, [])
    assert client.post("/v1/security/pii/detect", json={}).status_code == 422
    no_model = {"text": "a", "analyzers": ["model"]}
    assert client.post("/v1/security/pii/detect", json=no_model).status_code == 422
    client.app.dependency_overrides[pii_api.guard_transport] = lambda: httpx.MockTransport(  # type: ignore[attr-defined]
        lambda request: httpx.Response(503, text="loading")
    )
    response = client.post(
        "/v1/security/pii/detect",
        json={"text": TEXT, "analyzers": ["model"], "model": "gliner-multi-pii"},
    )
    assert response.status_code == 502


def test_unknown_guard_model_is_a_client_error_not_500() -> None:
    app = FastAPI()
    app.include_router(pii_api.router)
    response = TestClient(app).post(
        "/v1/security/pii/detect",
        json={"text": TEXT, "analyzers": ["model"], "model": "no-such-encoder"},
    )
    assert response.status_code in (400, 409), response.text


def test_siret_with_numero_marker_and_no_analyzers() -> None:
    spans = detect_regex("SIRET n° 732 829 320 00074")
    assert [(s.type, s.text) for s in spans] == [("FR_SIRET", "732 829 320 00074")]
    assert detect(TEXT, analyzers=()) == []


def test_sync_detect_and_entities_and_models_listing(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import docie_bench.serving.profile_resolver as resolver

    assert [s.type for s in detect(TEXT, entity_types=["EMAIL"])] == ["EMAIL"]
    encoder = SimpleNamespace(runtime=RuntimeKind.ENCODER, model="urchade/gliner_multi_pii-v1")
    chat = SimpleNamespace(runtime=RuntimeKind.LLAMACPP, model="lfm2.5-350m")
    records = [
        SimpleNamespace(spec=SimpleNamespace(name="gliner-multi-pii", launch=encoder)),
        SimpleNamespace(spec=SimpleNamespace(name="lfm2.5-350m", launch=chat)),
    ]
    monkeypatch.setattr(resolver, "_is_live", lambda record: True)
    assert detection.list_guard_models(records) == [
        {"name": "gliner-multi-pii", "model": "urchade/gliner_multi_pii-v1"}
    ]
    app = FastAPI()
    app.include_router(pii_api.router)
    entities = TestClient(app).get("/v1/security/pii/entities").json()
    assert [a["id"] for a in entities["analyzers"]] == ["regex", "model"]


def test_zero_min_score_reaches_encoder_and_repeated_values_keep_own_scores() -> None:
    import asyncio

    text = "Marie a appelé. Marie a payé."
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        payload = {
            "entities": [
                {"type": "person", "value": "Marie", "start": 0, "end": 5, "score": 0.60},
                {"type": "person", "value": "Marie", "start": 16, "end": 21, "score": 0.95},
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}],
                                          "docie_encoder": payload})

    guard = ModelProfile(
        name="gliner-multi-pii", base_url="http://encoder:8090/v1", api_key="x",
        model="gliner-multi-pii",
    )
    spans = asyncio.run(
        detection.detect_async(
            text, analyzers=["model"], guard_model=guard, min_score=0.0,
            transport=httpx.MockTransport(handler),
        )
    )
    assert calls[0]["threshold"] == 0.0
    assert [(s.start, s.score) for s in spans] == [(0, 0.60), (16, 0.95)]


def test_key_valid_nir_is_a_national_id_not_a_card() -> None:
    # 185057800105279 is Luhn-valid too; the NIR key decides.
    for text, value in (
        ("NIR 185057800105279.", "185057800105279"),
        ("NIR 1 85 05 78 001 052 79.", "1 85 05 78 001 052 79"),
        ("NIR 2 84 12 2A 004 012 84.", "2 84 12 2A 004 012 84"),
    ):
        assert [(s.type, s.text) for s in detect_regex(text)] == [("NATIONAL_ID", value)]
    assert detect_regex("NIR 185057800105278.", ["NATIONAL_ID"]) == []


def test_spaced_siret_is_not_a_card_and_nbsp_grouping_is_read() -> None:
    assert detect_regex("Ref 732 829 320 00074", ["CREDIT_CARD"]) == []
    spans = detect_regex("SIRET\xa0: 732\xa0829\xa0320\xa000074")
    assert [s.type for s in spans] == ["FR_SIRET"]
    assert [s.type for s in detect_regex("Card 4111 1111 1111 1111")] == ["CREDIT_CARD"]
