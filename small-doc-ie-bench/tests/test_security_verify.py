import json
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from docie_bench.api import app
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import verify_api

SOURCE = {
    "id": "invoice",
    "text": (
        "La facture FA-2024-118 a été émise le 12 mars 2024 par la société Acme. "
        "Le montant total TTC est de 1 250,00 EUR. Le paiement est attendu sous 30 jours."
    ),
}
ANSWER = (
    "La facture a été émise le 12/03/2024 par Acme. "
    "Le montant total TTC est de 1 520,00 EUR. "
    "Le client bénéficie d'un délai de règlement d'un mois."
)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, dict]]]:
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path.endswith("/rerank"):
            results = [{"index": i, "relevance_score": 0.4} for i in range(len(body["documents"]))]
            return httpx.Response(200, json={"results": results})
        verdict = {
            "verdict": "supported",
            "evidence": "Le paiement est attendu sous 30 jours.",
            "confidence": 0.82,
        }
        message = {"content": json.dumps(verdict)}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    def fake_resolve(*, model_profile: str, **_: object) -> ModelProfile:
        base_url = f"http://{model_profile}:8080/v1"
        return ModelProfile(
            name=model_profile, model=model_profile, base_url=base_url, api_key="x"
        )

    monkeypatch.setattr(verify_api, "resolve_extraction_profile", fake_resolve)
    verify_api.configure_http_transport(httpx.MockTransport(handler))
    yield seen
    verify_api.configure_http_transport(None)


def test_lexical_flags_a_changed_amount_as_contradicted() -> None:
    response = TestClient(app).post(
        "/v1/security/verify", json={"answer": ANSWER, "sources": [SOURCE], "method": "lexical"}
    )
    assert response.status_code == 200
    body = response.json()
    assert [c["verdict"] for c in body["claims"]] == ["supported", "contradicted", "unsupported"]
    contradicted = body["claims"][1]
    assert contradicted["evidence"][0]["quote"] == "Le montant total TTC est de 1 250,00 EUR."
    evidence = body["claims"][0]["evidence"][0]
    assert SOURCE["text"][evidence["start"] : evidence["end"]] == evidence["quote"]
    assert body["grounded_ratio"] == pytest.approx(1 / 3, abs=1e-3)


@pytest.mark.parametrize(
    "claim",
    [
        "Le paiement n'est pas attendu sous 30 jours.",  # negated wording
        "La facture FA-2024-118 comporte 3 articles.",  # adds a figure, changes none
    ],
)
def test_lexical_leaves_negation_and_added_figures_unsupported(claim: str) -> None:
    response = TestClient(app).post(
        "/v1/security/verify", json={"answer": claim, "sources": [SOURCE], "method": "lexical"}
    )
    assert [c["verdict"] for c in response.json()["claims"]] == ["unsupported"]


def test_auto_escalates_only_undecided_claims(calls: list[tuple[str, dict]]) -> None:
    response = TestClient(app).post(
        "/v1/security/verify",
        json={
            "answer": ANSWER,
            "sources": [SOURCE],
            "model": "lfm2.5-350m",
            "nli_model": "bge-reranker",
        },
    )
    assert response.status_code == 200
    claims = response.json()["claims"]
    assert [c["method"] for c in claims] == ["lexical", "lexical", "llm"]
    assert [path for path, _ in calls] == ["/v1/rerank", "/v1/chat/completions"]
    assert calls[1][1]["response_format"]["type"] == "json_schema"
    judged = claims[2]
    assert judged["verdict"] == "supported"
    assert judged["evidence"][0]["quote"] == "Le paiement est attendu sous 30 jours."


def test_explicit_nli_uses_model_as_the_reranker(calls: list[tuple[str, dict]]) -> None:
    response = TestClient(app).post(
        "/v1/security/verify",
        json={"answer": ANSWER, "sources": [SOURCE], "method": "nli", "model": "bge-reranker"},
    )
    assert response.status_code == 200
    assert {path for path, _ in calls} == {"/v1/rerank"}
    assert {c["method"] for c in response.json()["claims"]} == {"nli"}


def test_explicit_nli_without_model_is_rejected() -> None:
    response = TestClient(app).post(
        "/v1/security/verify", json={"answer": ANSWER, "sources": [SOURCE], "method": "nli"}
    )
    assert response.status_code == 400


def test_extraction_grounds_plain_scalar_results() -> None:
    response = TestClient(app).post(
        "/v1/security/verify/extraction",
        json={
            "result": {
                "invoice_number": "FA-2024-118",
                "total": 1250.0,
                "vat": 250.0,
                "vendor": "Globex",
            },
            "source_text": "Facture FA-2024-118\nAcme SARL\nTotal: 1 250,00 EUR",
        },
    )
    assert response.status_code == 200
    fields = {f["path"]: f for f in response.json()["fields"]}
    assert fields["invoice_number"]["grounded"] is True
    assert fields["total"]["evidence"][0]["quote"] == "Total: 1 250,00 EUR"
    assert fields["vendor"]["grounded"] is False
    # 250 is a substring of "1 250,00" but not the same amount.
    assert fields["vat"]["grounded"] is False
    assert response.json()["grounded_ratio"] == pytest.approx(0.5)


# --- review follow-ups ---------------------------------------------------------

from docie_bench.platform.security import verification as v  # noqa: E402

RERANKER = ModelProfile(
    name="bge-reranker", model="bge-reranker", base_url="http://r/v1", api_key="x"
)
JUDGE = ModelProfile(name="lfm2.5-350m", model="lfm2.5-350m", base_url="http://j/v1", api_key="x")


def _client_returning(payload: dict) -> httpx.AsyncClient:
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))
    return httpx.AsyncClient(transport=transport)


def _span(text: str) -> v.Span:
    return v.Span(source_id="s", text=text, start=0, end=len(text))


def test_signed_numbers_keep_their_sign() -> None:
    assert v.facts("The balance is -100 EUR.")[1] == {"-100"}
    assert v.facts("pages 10-20")[1] == {"10", "20"}
    [field] = v.verify_extraction({"balance": -100}, "Balance: -100 EUR")
    assert field.grounded is True


def test_extraction_keeps_sibling_fields_of_a_plain_record() -> None:
    result = {"amount": 100, "vendor": "Globex"}
    fields = {f.path: f for f in v.verify_extraction(result, "Total: 100")}
    assert fields["amount"].grounded is True
    assert fields["vendor"].grounded is False


async def test_nli_leaves_a_polarity_mismatch_undecided() -> None:
    claim = v.ClaimResult(index=0, text="The payment is not due within 30 days.", start=0, end=0)
    async with _client_returning({"results": [{"index": 0, "relevance_score": 3.0}]}) as client:
        await v.nli_check(
            claim, [_span("The payment is due within 30 days.")],
            profile=RERANKER, http_client=client, threshold=0.5,
        )
    assert claim.verdict != "supported"
    assert claim.decided is False


async def test_nli_score_does_not_depend_on_other_candidates() -> None:
    scores = []
    for results in (
        [{"index": 0, "relevance_score": 0.4}],
        [{"index": 0, "relevance_score": 0.4}, {"index": 1, "relevance_score": -0.1}],
    ):
        claim = v.ClaimResult(index=0, text="Payment is due in 30 days.", start=0, end=0)
        spans = [_span("Payment is due in 30 days."), _span("Shipping is free.")]
        async with _client_returning({"results": results}) as client:
            await v.nli_check(claim, spans, profile=RERANKER, http_client=client, threshold=0.5)
        scores.append(claim.score)
    assert scores[0] == scores[1]


async def test_judge_verdict_without_anchored_evidence_is_not_supported() -> None:
    claim = v.ClaimResult(index=0, text="The balance is 200 EUR.", start=0, end=0)
    span = _span("The balance is 100 EUR.")
    claim.evidence = [v._quote(span)]
    verdict = {"verdict": "supported", "evidence": "", "confidence": 0.9}
    payload = {"choices": [{"message": {"content": json.dumps(verdict)}}]}
    async with _client_returning(payload) as client:
        await v.llm_check(
            claim, [span], profile=JUDGE, http_client=client, sources={"s": span.text}
        )
    assert claim.verdict == "unsupported"
    assert claim.evidence == []


async def test_reranker_score_contract_comes_from_the_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def deployments():
        return [{"spec": {"name": "colbert-k2f9", "launch": {"alias": "lfm2.5-colbert-350m"}}}]

    async def store():
        return [{"name": "lfm2.5-colbert-350m", "family": "multi_vector"}]

    monkeypatch.setattr("docie_bench.inngest.serving_api.list_deployments", deployments)
    monkeypatch.setattr("docie_bench.inngest.serving_api.list_store", store)
    assert await verify_api.reranker_returns_logits("colbert-k2f9") is False
    assert await verify_api.reranker_returns_logits("bge-reranker") is True
