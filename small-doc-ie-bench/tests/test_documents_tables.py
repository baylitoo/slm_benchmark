from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docie_bench.api import app
from docie_bench.platform.documents import tables as tables_mod
from docie_bench.platform.documents.tables import (
    Box,
    ExtractedTable,
    detect_tables,
    merge_continued,
    normalize_number,
    parse_html_tables,
    parse_markdown_tables,
)


def _row(page: int, y: float, cells: list[tuple[float, str]]) -> list[Box]:
    boxes: list[Box] = []
    for x, text in cells:
        # One box per word, 5pt per character, like a text layer's word boxes.
        for word in text.split():
            boxes.append(Box(page, x, y, x + 5 * len(word), y + 10, word))
            x += 5 * len(word) + 3
    return boxes


def _invoice_page(page: int = 1) -> list[Box]:
    boxes = _row(page, 40, [(72, "Quarterly statement for account holder")])
    boxes += _row(page, 100, [(72, "Item"), (250, "Unit price"), (360, "Qty"), (430, "Total")])
    blue = [(72, "Blue widget"), (250, "1 234,56"), (360, "2"), (430, "2 469,12")]
    boxes += _row(page, 116, blue)
    boxes += _row(page, 132, [(72, "Red gadget"), (250, "10,00"), (360, "15"), (430, "150,00")])
    boxes += _row(page, 220, [(72, "Payment is due within thirty days of receipt")])
    return boxes


def test_geometry_finds_the_table_between_paragraphs() -> None:
    [table] = detect_tables(_invoice_page())
    assert table.header == ["Item", "Unit price", "Qty", "Total"]
    assert table.rows == [
        ["Blue widget", "1 234,56", "2", "2 469,12"],
        ["Red gadget", "10,00", "15", "150,00"],
    ]
    assert table.page == 1
    assert table.confidence == 1.0
    assert table.bbox is not None
    assert table.bbox[1] == 100


def test_a_wrapped_cell_joins_the_row_above() -> None:
    boxes = _row(1, 100, [(72, "Item"), (250, "Unit price"), (360, "Qty"), (430, "Total")])
    boxes += _row(1, 116, [(72, "Blue widget"), (250, "1,00"), (360, "2"), (430, "2,00")])
    boxes += _row(1, 128, [(72, "(refurbished)")])
    boxes += _row(1, 142, [(72, "Red"), (250, "1,00"), (360, "1"), (430, "1,00")])
    [table] = detect_tables(boxes)
    assert table.rows[0][0] == "Blue widget (refurbished)"
    assert len(table.rows) == 2


def test_airy_rows_stay_one_table_and_two_column_prose_is_not_a_table() -> None:
    boxes: list[Box] = []
    for i, row in enumerate([["Item", "Qty"], ["Blue", "2"], ["Red", "15"]]):
        boxes += _row(1, 100 + 30 * i, [(72, row[0]), (300, row[1])])
    [table] = detect_tables(boxes)
    assert len(table.rows) == 2

    prose: list[Box] = []
    for i in range(6):
        prose += _row(2, 100 + 14 * i, [(72, f"left column prose sentence number {i}")])
        prose += _row(2, 100 + 14 * i, [(320, f"right column prose sentence number {i}")])
    assert detect_tables(prose) == []


def test_ocr_layout_clusters_backend_boxes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from docie_bench.schemas.common import BoundingBox, OCRBlock

    scale = 150 / 72  # pixel-space boxes, as PaddleOCR returns them
    blocks = [
        OCRBlock(
            id=f"b{i}",
            text=b.text,
            page=b.page,
            bbox=BoundingBox(x0=b.x0 * scale, y0=b.y0 * scale, x1=b.x1 * scale, y1=b.y1 * scale),
            source="paddleocr",
        )
        for i, b in enumerate(_invoice_page())
    ]

    class _Backend:
        def __init__(self, out: list[OCRBlock]) -> None:
            self.out = out

        def extract(self, _path: Path) -> list[OCRBlock]:
            return self.out

    monkeypatch.setattr("docie_bench.ocr.factory.get_ocr_backend", lambda _n: _Backend(blocks))
    doc = tmp_path / "scan.png"
    doc.write_bytes(b"x")
    [table] = tables_mod.extract_tables(doc, strategy="ocr_layout", ocr_backend="paddleocr")
    assert table.header == ["Item", "Unit price", "Qty", "Total"]
    assert table.strategy == "ocr_layout"

    no_geometry = [blk.model_copy(update={"bbox": None}) for blk in blocks]
    monkeypatch.setattr("docie_bench.ocr.factory.get_ocr_backend", lambda _n: _Backend(no_geometry))
    with pytest.raises(tables_mod.TableError):
        tables_mod.extract_tables(doc, strategy="ocr_layout", ocr_backend="paddleocr")


def test_same_header_on_the_next_page_merges() -> None:
    tables = detect_tables(_invoice_page(1) + _invoice_page(2))
    [merged] = merge_continued(tables)
    assert merged.pages == [1, 2]
    assert len(merged.rows) == 4


def test_markdown_and_html_tables_parse() -> None:
    md = "Some text\n\n| Item | Total |\n|---|---:|\n| Blue \\| big | 10,00 |\n| Red | |\n"
    [(header, rows)] = parse_markdown_tables(md)
    assert header == ["Item", "Total"]
    assert rows == [["Blue | big", "10,00"], ["Red", ""]]
    html = (
        "<table><tr><th>A</th><th colspan='2'>B</th></tr>"
        "<tr><td>1</td><td>2</td><td>3</td></tr></table>"
    )
    [(header, rows)] = parse_html_tables(html)
    assert header == ["A", "B", ""]
    assert rows == [["1", "2", "3"]]


def test_html_rowspan_keeps_later_cells_in_their_columns() -> None:
    html = (
        "<table><tr><th>Item</th><th>Qty</th><th>Total</th></tr>"
        "<tr><td rowspan='2'>Widget</td><td>1</td><td>10</td></tr>"
        "<tr><td>2</td><td>20</td></tr></table>"
    )
    [(header, rows)] = parse_html_tables(html)
    assert header == ["Item", "Qty", "Total"]
    assert rows == [["Widget", "1", "10"], ["", "2", "20"]]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1 234,56", "1234.56"),
        ("1 234,56 €", "1234.56"),
        ("12 345", "12345"),
        ("1.234,56", "1234.56"),
        ("-3,5", "-3.5"),
        ("(42,00)", "-42.00"),
        ("12,5 %", "12.5%"),
        ("1234.5", "1234.5"),
        ("12/03/2024", None),
        ("12.03.2024", None),
        ("00123", None),
        ("Blue widget", None),
    ],
)
def test_fr_number_normalization(raw: str, expected: str | None) -> None:
    assert normalize_number(raw) == expected


def test_api_returns_tables_csv_and_strategies(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_boxes(path: Path, *, pages: list[int] | None, ocr: bool) -> list[Box]:
        seen.update(pages=pages, ocr=ocr)
        return _invoice_page(1) + _invoice_page(2)

    monkeypatch.setattr(tables_mod, "liteparse_boxes", fake_boxes)
    client = TestClient(app)
    pdf = ("statement.pdf", b"%PDF-1.4\n%fake\n", "application/pdf")
    response = client.post(
        "/v1/documents/tables",
        files={"file": pdf},
        data={"strategy": "geometry", "pages": "1-2", "normalize_numbers": "true"},
    )
    assert response.status_code == 200, response.text
    [table] = response.json()["tables"]
    assert seen == {"pages": [1, 2], "ocr": False}
    assert table["pages"] == [1, 2]
    assert table["rows"][0] == ["Blue widget", "1234.56", "2", "2469.12"]

    csv_response = client.post(
        "/v1/documents/tables",
        files={"file": pdf},
        data={"format": "csv", "merge_pages": "false"},
    )
    assert csv_response.text.startswith("Item,Unit price,Qty,Total\nBlue widget,\"1 234,56\"")

    bad = client.post("/v1/documents/tables", files={"file": pdf}, data={"pages": "x"})
    assert bad.status_code == 422

    monkeypatch.undo()
    unreadable = client.post("/v1/documents/tables", files={"file": pdf})
    assert unreadable.status_code == 422
    assert "Could not read the PDF" in unreadable.json()["detail"]


def test_strategies_report_an_undeployed_vision_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from docie_bench.platform.documents.table_vlm import TableVLMBackend

    def unresolvable(self: TableVLMBackend) -> None:
        raise RuntimeError("no live deployment of 'minicpm-ocr-1.0'")

    monkeypatch.setattr(TableVLMBackend, "resolve", unresolvable)
    names = {s["name"]: s for s in TestClient(app).get("/v1/documents/tables/strategies").json()}
    assert set(names) == {"geometry", "ocr_layout", "vlm"}
    assert names["geometry"]["available"] is True
    assert names["vlm"]["available"] is False
    assert "no live deployment" in names["vlm"]["detail"]


def test_vlm_strategy_parses_the_model_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from docie_bench.platform.documents.table_vlm import TableVLMBackend

    class _Image:
        page = 3

        def data_url(self) -> str:
            return "data:image/png;base64,AAAA"

    profile = type("P", (), {"vision_max_pages": 4, "vision_pdf_dpi": 150, "timeout_seconds": 5})
    monkeypatch.setattr(TableVLMBackend, "_profile", lambda self: profile)
    monkeypatch.setattr("docie_bench.vision.load_document_images", lambda *a, **k: [_Image()])
    monkeypatch.setattr(
        TableVLMBackend,
        "_transcribe",
        lambda self, *a: "| Item | Total |\n| --- | --- |\n| Blue | 10,00 |",
    )
    doc = tmp_path / "scan.png"
    doc.write_bytes(b"x")
    tables = tables_mod.extract_tables(doc, strategy="vlm", model="nuextract3", numbers=True)
    assert [t.model_dump(include={"page", "header", "rows", "strategy"}) for t in tables] == [
        {"page": 3, "header": ["Item", "Total"], "rows": [["Blue", "10.00"]], "strategy": "vlm"}
    ]
    assert isinstance(tables[0], ExtractedTable)
