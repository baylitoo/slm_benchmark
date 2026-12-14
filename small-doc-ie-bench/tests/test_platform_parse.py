from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docie_bench.api import app
from docie_bench.ocr import service
from docie_bench.ocr.base import OCRBackend
from docie_bench.ocr.service import OCRProcessor
from docie_bench.platform.documents import parsing
from docie_bench.schemas.common import BoundingBox, OCRBlock


class FakeLayoutBackend(OCRBackend):
    name = "paddleocr"

    def extract(self, path: Path) -> list[OCRBlock]:
        def block(page: int, idx: int, text: str, y0: float, y1: float) -> OCRBlock:
            return OCRBlock(
                id=f"b{page}_{idx}",
                text=text,
                page=page,
                bbox=BoundingBox(x0=10, y0=y0, x1=200, y1=y1),
                source="paddleocr",
                confidence=0.9,
            )

        return [
            block(1, 0, "Invoice INV-1", 10, 40),
            block(1, 1, "Total due: 120.00 EUR", 60, 75),
            block(1, 2, "- shipping included", 77, 92),
            block(2, 0, "Page two footer", 10, 25),
        ]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(service, "get_ocr_backend", lambda name, language=None: FakeLayoutBackend())
    monkeypatch.setattr(parsing, "_processor", lambda: OCRProcessor())
    return TestClient(app)


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (240, 120), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_parse_normalizes_blocks_pages_and_markdown(client: TestClient) -> None:
    response = client.post(
        "/v1/documents/parse",
        files={"file": ("scan.png", _png(), "image/png")},
        data={"strategy": "paddleocr"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "paddleocr"
    assert body["page_count"] == 2
    first = body["pages"][0]
    assert (first["width"], first["height"]) == (240, 120)
    assert first["blocks"][0]["bbox"] == [10, 10, 200, 40]
    assert first["blocks"][2]["kind"] == "list_item"
    assert first["markdown"] == "## Invoice INV-1\n\nTotal due: 120.00 EUR\n- shipping included"
    assert body["text"].startswith("Invoice INV-1\nTotal due")
    assert body["cache_hit"] is False


def test_parse_page_range_and_formats_shape_the_response(client: TestClient) -> None:
    response = client.post(
        "/v1/documents/parse",
        files={"file": ("scan.png", _png(), "image/png")},
        data={"strategy": "paddleocr", "pages": "2", "formats": "text"},
    )

    body = response.json()
    assert [page["page"] for page in body["pages"]] == [2]
    assert body["text"] == "Page two footer"
    assert body["markdown"] is None
    assert body["pages"][0]["blocks"] == []


def test_parse_rejects_bad_requests_before_running(client: TestClient) -> None:
    pdf_only = client.post(
        "/v1/documents/parse",
        files={"file": ("scan.png", _png(), "image/png")},
        data={"strategy": "liteparse"},
    )
    bad_range = client.post(
        "/v1/documents/parse",
        files={"file": ("scan.png", _png(), "image/png")},
        data={"strategy": "paddleocr", "pages": "3-1"},
    )

    assert pdf_only.status_code == 415
    assert bad_range.status_code == 422


def test_page_range_caps_the_total_across_disjoint_ranges() -> None:
    assert parsing.parse_page_range("1-3,5") == {1, 2, 3, 5}
    spec = ",".join(f"{i * 6000 + 1}-{i * 6000 + 5999}" for i in range(2))
    with pytest.raises(parsing.ParseError, match="at most"):
        parsing.parse_page_range(spec)


def test_latency_includes_page_size_extraction(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    now = {"t": 100.0}

    def slow_sizes(path: Path) -> dict[int, tuple[float, float]]:
        now["t"] += 2.5
        return {1: (240.0, 120.0)}

    monkeypatch.setattr(parsing, "page_sizes", slow_sizes)
    monkeypatch.setattr(parsing.time, "perf_counter", lambda: now["t"])
    scan = tmp_path / "scan.png"
    scan.write_bytes(_png())

    assert parsing.parse_document(scan, strategy="paddleocr").latency_ms == 2500


def test_strategies_report_availability_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        parsing, "_unavailable_reason", lambda name, module: None if name == "liteparse" else "no"
    )
    strategies = {s["id"]: s for s in TestClient(app).get("/v1/documents/parse/strategies").json()}

    assert set(strategies) == {"liteparse", "tesseract", "paddleocr", "xiaomi", "minicpm"}
    assert strategies["liteparse"]["available"] is True
    assert strategies["liteparse"]["outputs"]["layout"] is True
    assert strategies["xiaomi"] == {**strategies["xiaomi"], "available": False, "reason": "no"}
    assert strategies["xiaomi"]["outputs"]["markdown"] == "native"
