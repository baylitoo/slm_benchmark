import base64
import io
import json
from collections.abc import Sequence

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents import classify_api
from docie_bench.platform.documents.classification import (
    ChatClassifier,
    DocumentText,
    EncoderClassifier,
    LabelScore,
    LabelSpec,
    RulesClassifier,
    preset_labels,
)
from docie_bench.platform.documents.splitting import (
    PageEvidence,
    PdfWriterUnavailableError,
    page_marker,
    split_segments,
)

LABELS = preset_labels()


def _scores(top: str, score: float) -> list[LabelScore]:
    rest = [spec.name for spec in LABELS if spec.name != top]
    share = (1.0 - score) / len(rest)
    return [LabelScore(label=top, score=score), *(LabelScore(label=n, score=share) for n in rest)]


# --- boundary heuristics ------------------------------------------------------


def test_page_marker_reads_counters_but_not_dates() -> None:
    assert page_marker("FACTURE\n...\nPage 2 sur 3") == page_marker("x\nPage 2 of 3")
    assert page_marker("x\nPage 2 of 3").number == 2  # type: ignore[union-attr]
    assert page_marker("Header\n1/4") is not None
    assert page_marker("Date: 01/12/2026\nTotal 3/4 paid") is None


def test_split_uses_counters_titles_and_label_changes() -> None:
    pages = [
        PageEvidence(page=1, text="INVOICE\nFacture 42\nPage 1/2", scores=_scores("invoice", 0.9)),
        # The counter keeps page 2 in the invoice although its label flickers.
        PageEvidence(page=2, text="Total TTC 120\nPage 2/2", scores=_scores("receipt", 0.8)),
        PageEvidence(page=3, text="PURCHASE ORDER\nPO 7", scores=_scores("purchase order", 0.85)),
        PageEvidence(page=4, text="Line items, continued", scores=_scores("purchase order", 0.7)),
        PageEvidence(page=5, text="", scores=None),
        # Same type again: a title page after an untitled one starts a new order.
        PageEvidence(page=6, text="PURCHASE ORDER\nPO 8", scores=_scores("purchase order", 0.8)),
    ]

    segments = split_segments(pages, LABELS)

    assert [(s.start_page, s.end_page, s.label) for s in segments] == [
        (1, 2, "invoice"),
        (3, 5, "purchase order"),
        (6, 6, "purchase order"),
    ]
    assert "title" in segments[2].reasons[0]


def test_announced_page_count_closes_a_document() -> None:
    pages = [
        PageEvidence(page=1, text="Releve\nPage 1/1", scores=_scores("bank statement", 0.9)),
        PageEvidence(page=2, text="more lines", scores=_scores("bank statement", 0.9)),
    ]
    assert [(s.start_page, s.end_page) for s in split_segments(pages, LABELS)] == [(1, 1), (2, 2)]


def test_back_to_back_titled_documents_of_one_type_split() -> None:
    pages = [
        PageEvidence(page=n, text=f"RECEIPT\nShop {n}\nPaid", scores=_scores("receipt", 0.9))
        for n in (1, 2, 3)
    ]
    assert [(s.start_page, s.end_page) for s in split_segments(pages, LABELS)] == [
        (1, 1),
        (2, 2),
        (3, 3),
    ]


# --- backends -----------------------------------------------------------------


async def test_rules_baseline_reads_french_documents() -> None:
    scores = await RulesClassifier().score(
        "FACTURE\nNuméro de facture 2026-001\nTotal HT 100\nTVA 20\nTotal TTC 120",
        LABELS,
        multi_label=False,
    )
    assert scores[0].label == "invoice"
    assert scores[0].score > 0.9


def _profile(model: str) -> ModelProfile:
    return ModelProfile(name=model, model=model, base_url="http://serving/v1", api_key="k")


async def test_chat_backend_sends_an_enum_schema_and_reads_the_answer() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.update(body)
        content = json.dumps({"label": "payslip", "confidence": 0.8})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        scores = await ChatClassifier(profile=_profile("lfm2.5-350m"), client=client).score(
            "Bulletin de paie", LABELS, multi_label=False
        )

    schema = seen["response_format"]["json_schema"]["schema"]  # type: ignore[index]
    assert "payslip" in schema["properties"]["label"]["enum"]
    assert scores[0].label == "payslip"
    assert scores[0].score == pytest.approx(0.8)


async def _chat_scores(answer: dict[str, object], labels, **profile_fields):
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        content = json.dumps(answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    profile = ModelProfile(
        name="gemma4-e2b", model="gemma4-e2b", base_url="http://serving/v1", api_key="k",
        **profile_fields,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        scores = await ChatClassifier(profile=profile, client=client).score(
            "Invoice 42", labels, multi_label=False
        )
    return seen, scores


async def test_chat_backend_honors_a_json_object_profile() -> None:
    labels = [LabelSpec(name="invoice"), LabelSpec(name="receipt")]
    seen, scores = await _chat_scores(
        {"label": "invoice", "confidence": 0.9}, labels, response_format_style="json_object"
    )
    assert seen["response_format"] == {"type": "json_object"}
    assert '"enum"' in seen["messages"][-1]["content"]  # type: ignore[index]
    assert scores[0].label == "invoice"


async def test_chat_low_confidence_pick_stays_the_prediction() -> None:
    labels = [LabelSpec(name="receipt"), LabelSpec(name="invoice")]
    _, scores = await _chat_scores({"label": "invoice", "confidence": 0.4}, labels)
    assert scores[0].label == "invoice"
    assert scores[1].score <= scores[0].score


class _Gliner2Backend:
    """Stands in for the GLiNER2 backend behind the real encoder server."""

    def __init__(self, answer: object) -> None:
        self.answer = answer
        self.tasks: dict[str, object] = {}

    def predict(self, text: str, labels: list[str], threshold: float) -> list[dict[str, object]]:
        return []

    def classify(self, text: str, tasks: dict[str, object]) -> dict[str, object]:
        self.tasks = tasks
        return dict.fromkeys(tasks, self.answer)


async def _encoder_scores(answer: object, *, multi_label: bool):
    from docie_bench.encoders.server import create_encoder_app

    backend = _Gliner2Backend(answer)
    app = create_encoder_app(model_id="gliner2-multi", backend=backend)
    labels = [LabelSpec(name="invoice"), LabelSpec(name="receipt"), LabelSpec(name="contract")]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        scores = await EncoderClassifier(profile=_profile("gliner2-multi"), client=client).score(
            "Invoice 42", labels, multi_label=multi_label
        )
    return backend, scores


async def test_encoder_backend_classifies_through_the_encoder_server() -> None:
    answer = {"label": "invoice", "confidence": 0.7}
    backend, scores = await _encoder_scores(answer, multi_label=False)
    [task] = backend.tasks.values()
    assert task["labels"] == ["invoice", "receipt", "contract"]  # type: ignore[index]
    assert [(s.label, s.score) for s in scores][0] == ("invoice", 0.7)

    _, multi = await _encoder_scores(["receipt", "invoice"], multi_label=True)
    assert {s.label for s in multi if s.score == 1.0} == {"receipt", "invoice"}


# --- API ----------------------------------------------------------------------


class FakeClassifier:
    name = "fake"

    def __init__(self, by_keyword: dict[str, str]) -> None:
        self.by_keyword = by_keyword

    async def score(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        for keyword, label in self.by_keyword.items():
            if keyword in text:
                return _scores(label, 0.9)
        return _scores("other", 0.9)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    pages = ["INVOICE\nPage 1/2", "Total\nPage 2/2", "CONTRACT\nBetween the parties"]
    monkeypatch.setattr(
        classify_api, "read_document", lambda data, suffix: DocumentText(pages, "pdf_text")
    )

    async def fake_build(
        backend: str, model: str | None, http: httpx.AsyncClient
    ) -> FakeClassifier:
        return FakeClassifier({"INVOICE": "invoice", "Total": "invoice", "CONTRACT": "contract"})

    monkeypatch.setattr(classify_api, "build_classifier", fake_build)
    app = FastAPI()
    app.include_router(classify_api.router)
    return TestClient(app)


def _pdf_b64(pages: int) -> str:
    pdfium = pytest.importorskip("pypdfium2")
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(200, 200)
    buffer = io.BytesIO()
    doc.save(buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def test_classify_endpoint_scores_document_and_pages(client: TestClient) -> None:
    response = client.post(
        "/v1/documents/classify",
        json={
            "content_b64": base64.b64encode(b"%PDF").decode(),
            "filename": "a.pdf",
            "per_page": True,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["top"] == "invoice"
    assert body["page_count"] == 3
    assert [p["top"] for p in body["pages"]] == ["invoice", "invoice", "contract"]


def test_split_endpoint_returns_segments(client: TestClient) -> None:
    response = client.post(
        "/v1/documents/split",
        json={"content_b64": base64.b64encode(b"%PDF").decode(), "filename": "bundle.pdf"},
    )
    assert response.status_code == 200, response.text
    segments = response.json()["segments"]
    assert [(s["start_page"], s["end_page"], s["label"]) for s in segments] == [
        (1, 2, "invoice"),
        (3, 3, "contract"),
    ]
    assert segments[0]["content_b64"] is None


def test_split_download_returns_one_pdf_per_segment(client: TestClient) -> None:
    pdfium = pytest.importorskip("pypdfium2")
    response = client.post(
        "/v1/documents/split",
        json={"content_b64": _pdf_b64(3), "filename": "bundle.pdf", "download": True},
    )
    segments = response.json()["segments"]
    assert segments[0]["filename"] == "bundle-01-invoice-p1-2.pdf"
    assert len(pdfium.PdfDocument(base64.b64decode(segments[0]["content_b64"]))) == 2


def test_split_without_a_pdf_writer_still_returns_segments(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_writer(data: bytes, segments: object) -> list[bytes]:
        raise PdfWriterUnavailableError("split download needs pypdfium2")

    monkeypatch.setattr(classify_api, "split_pdf", no_writer)
    response = client.post(
        "/v1/documents/split",
        json={
            "content_b64": base64.b64encode(b"%PDF").decode(),
            "filename": "bundle.pdf",
            "download": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["segments"]) == 2
    assert body["segments"][0]["content_b64"] is None
    assert "pypdfium2" in body["notes"][0]


def test_a_corrupt_pdf_is_a_client_error() -> None:
    app = FastAPI()
    app.include_router(classify_api.router)
    response = TestClient(app).post(
        "/v1/documents/classify",
        json={"content_b64": base64.b64encode(b"not a pdf").decode(), "filename": "x.pdf"},
    )
    assert response.status_code == 422


def test_non_rules_backend_requires_a_model(client: TestClient) -> None:
    response = client.post("/v1/documents/classify", json={"text": "x", "backend": "chat"})
    assert response.status_code == 422
