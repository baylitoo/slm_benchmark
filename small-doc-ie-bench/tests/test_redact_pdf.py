import base64
import io
import json
from pathlib import Path

import httpx
import pdf_inspector
import pytest
from fastapi.testclient import TestClient
from liteparse import LiteParse
from PIL import Image

from docie_bench.api import app
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import redact_api, redaction
from docie_bench.platform.security.redaction import PageWords, Span, Word

FIXTURE = Path(__file__).parent / "fixtures" / "redaction" / "contact_sheet.pdf"


def _page() -> PageWords:
    page = PageWords(page=1, width=595, height=842)
    page.words = [
        Word("Call", 0, 10, 10, 30, 20),
        Word("+33", 0, 35, 10, 55, 20),
        Word("6", 0, 60, 10, 65, 20),
        Word("12", 1, 10, 30, 25, 40),
        Word("34", 1, 30, 30, 45, 40),
        Word("today", 1, 50, 30, 80, 40),
    ]
    page.build_text()
    return page


def test_span_maps_to_one_box_per_line() -> None:
    page = _page()
    assert page.text == "Call +33 6\n12 34 today"
    start = page.text.index("+33")
    end = page.text.index(" today")
    boxes = redaction.boxes_for_spans(page, [Span("PHONE", "regex", start, end)])
    assert [(b.bbox.x0, b.bbox.x1) for b in boxes] == [(34.0, 66.0), (9.0, 46.0)]
    assert {b.type for b in boxes} == {"PHONE"}


def test_overlapping_spans_never_shrink_coverage() -> None:
    page = _page()
    term = Span("CUSTOM", "term", 0, len("Call"))
    model = Span("PERSON", "model", 0, len("Call +33"))
    boxes = redaction.boxes_for_spans(page, [term, model])
    assert max(b.bbox.x1 for b in boxes) == 56.0


def test_terms_match_whole_words_case_insensitively() -> None:
    spans = redaction.term_spans("Jane  MARTIN and Janet", ["jane martin", "jane"])
    assert [(s.start, s.end) for s in spans] == [(0, 12), (0, 4)]


def _text(pdf: bytes) -> str:
    return "\n".join(p.text for p in redaction.read_pages(pdf, ocr=False))


def _inspector_text(pdf: bytes, page: int) -> str:
    """Text as an independent reader (not liteparse) sees it."""
    items = pdf_inspector.extract_text_with_positions_bytes(pdf)
    return " ".join(i.text for i in items if i.page == page and i.item_type == "text")


async def _detect(pdf: bytes, **kwargs: object) -> list[redaction.RedactionBox]:
    pages = redaction.read_pages(pdf, ocr=False)
    return await redaction.detect(
        pages,
        entity_types=None,
        use_regex=True,
        guard=None,
        http_client=None,
        terms=["Jane Martin"],
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_raster_burn_leaves_no_text(tmp_path: Path) -> None:
    pdf = FIXTURE.read_bytes()
    boxes = await _detect(pdf)
    assert {b.type for b in boxes} == {"CUSTOM", "EMAIL", "PHONE", "IBAN"}
    out, method = redaction.burn(pdf, boxes, method="rasterize")
    assert method == "rasterize"
    assert "jane.martin@example.com" not in _text(out)
    # The pixels under the email box are painted black in the rebuilt page.
    out_path = tmp_path / "out.pdf"
    out_path.write_bytes(out)
    shot = LiteParse(dpi=72.0, quiet=True).screenshot(out_path)[0]
    image = Image.open(io.BytesIO(shot.image_bytes)).convert("RGB")
    email = next(b for b in boxes if b.type == "EMAIL").bbox
    centre = (int((email.x0 + email.x1) / 2), int((email.y0 + email.y1) / 2))
    assert image.getpixel(centre) == (0, 0, 0)


@pytest.mark.asyncio
async def test_vector_burn_removes_only_the_boxed_text() -> None:
    pytest.importorskip("pymupdf")
    pdf = FIXTURE.read_bytes()
    # Page 1 only: a box on the rotated page 2 forces the raster fallback.
    boxes = [b for b in await _detect(pdf) if b.page == 1]
    out, method = redaction.burn(pdf, boxes, method="redact")
    text = _inspector_text(out, 1)
    assert method == "redact"
    for value in ("jane.martin", "Martin", "FR76", "+33", "56 78"):
        assert value not in text
    assert "Invoice total 120 EUR" in text
    assert "Customer:" in text
    assert redaction.residual_words(out, boxes) == 0
    assert b"Jane Martin" not in out  # document metadata is cleared too


def test_rotated_page_falls_back_to_rasterizing() -> None:
    pytest.importorskip("pymupdf")
    pdf = FIXTURE.read_bytes()
    box = redaction.RedactionBox(
        id="p2-1", page=2, type="EMAIL", bbox={"x0": 0, "y0": 0, "x1": 842, "y1": 595}
    )
    out, method = redaction.burn(pdf, [box], method="redact")
    assert method == "rasterize"
    assert "jane.martin" not in _inspector_text(out, 2)


@pytest.mark.asyncio
async def test_scanned_page_detects_multi_token_values() -> None:
    scanned, _ = redaction.burn(FIXTURE.read_bytes(), [], method="rasterize")
    pages = redaction.read_pages(scanned, ocr=True)
    boxes = await redaction.detect(
        pages[:1], entity_types=None, use_regex=True, guard=None, http_client=None, terms=[]
    )
    assert {"EMAIL", "PHONE", "IBAN"} <= {b.type for b in boxes}


def test_api_preview_then_apply() -> None:
    client = TestClient(app)
    b64 = base64.b64encode(FIXTURE.read_bytes()).decode()
    preview = client.post(
        "/v1/security/redact/pdf",
        json={"content_b64": b64, "entity_types": ["EMAIL"], "ocr": False, "mode": "preview"},
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert [b["type"] for b in body["pages"][0]["boxes"]] == ["EMAIL"]
    # The rotated page's email is either boxed or flagged unread, depending on
    # whether the installed liteparse places rotated text -- never skipped.
    rotated_boxed = [b["type"] for b in body["pages"][1]["boxes"]] == ["EMAIL"]
    assert rotated_boxed != (body["unread_pages"] == [2])
    boxes = [b for page in body["pages"] for b in page["boxes"]]
    assert "jane" not in preview.text.lower()

    applied = client.post(
        "/v1/security/redact/pdf/apply",
        json={"content_b64": b64, "filename": "sheet.pdf", "boxes": boxes},
    )
    assert applied.status_code == 200, applied.text
    result = applied.json()
    assert result["filename"] == "sheet.redacted.pdf"
    assert result["report"]["by_type"] == {"EMAIL": len(boxes)}
    assert result["report"]["residual_words"] == 0
    assert "jane.martin" not in _text(base64.b64decode(result["pdf_b64"]))


def test_api_model_analyzer_uses_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][0]["content"]
        start = text.find("Jane Martin")
        entities = (
            [{"type": "person", "value": "Jane Martin", "start": start, "end": start + 11}]
            if start >= 0
            else []
        )
        return httpx.Response(200, json={"docie_encoder": {"entities": entities}})

    guard = ModelProfile(
        name="gliner-multi-pii", model="gliner-multi-pii", base_url="http://guard/v1", api_key="k"
    )
    monkeypatch.setattr(redact_api, "_resolve_guard", lambda selector: guard)
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(redact_api, "_http_client", lambda: httpx.AsyncClient(transport=transport))
    response = TestClient(app).post(
        "/v1/security/redact/pdf",
        json={
            "content_b64": base64.b64encode(FIXTURE.read_bytes()).decode(),
            "entity_types": ["PERSON"],
            "analyzers": ["model"],
            "guard_model": "gliner-multi-pii",
            "ocr": False,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["report"]["by_type"] == {"PERSON": 1}


def test_api_apply_rejects_boxes_outside_the_pdf() -> None:
    box = {"id": "x", "page": 9, "type": "EMAIL", "bbox": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}}
    response = TestClient(app).post(
        "/v1/security/redact/pdf/apply",
        json={"content_b64": base64.b64encode(FIXTURE.read_bytes()).decode(), "boxes": [box]},
    )
    assert response.status_code == 400


def test_api_rejects_non_pdf() -> None:
    response = TestClient(app).post(
        "/v1/security/redact/pdf", json={"content_b64": base64.b64encode(b"hello").decode()}
    )
    assert response.status_code == 400
