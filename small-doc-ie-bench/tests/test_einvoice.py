import copy
import zlib
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform.documents import einvoice_api
from docie_bench.platform.documents.einvoice import extraction
from docie_bench.platform.documents.einvoice.cii import generate_cii
from docie_bench.platform.documents.einvoice.model import Profile
from docie_bench.platform.documents.einvoice.parsing import parse_document
from docie_bench.platform.documents.einvoice.pdf import build_facturx_pdf
from docie_bench.platform.documents.einvoice.validator import validate_invoice
from docie_bench.platform.documents.einvoice.xmlutil import EInvoiceError

FIXTURES = Path(__file__).parent / "fixtures" / "einvoice"
CII = (FIXTURES / "cii_en16931.xml").read_bytes()
UBL = (FIXTURES / "ubl_invoice.xml").read_bytes()


def _rules(report):
    return {f.rule for f in report.findings}


def test_cii_fixture_reads_and_passes():
    parsed = parse_document(CII)
    assert (parsed.format, parsed.profile) == ("cii", Profile.EN16931)
    inv = parsed.invoice
    assert (inv.seller.siren, inv.seller.siret) == ("732829320", "73282932000009")
    assert [line.net_amount for line in inv.lines] == [
        Decimal("450.00"),
        Decimal("200.00"),
        Decimal("300.00"),
    ]
    assert inv.totals.due_payable == Decimal("1096.50")
    report = validate_invoice(inv)
    assert report.findings == []


def test_ubl_fixture_with_document_allowance_passes():
    parsed = parse_document(UBL)
    assert parsed.format == "ubl"
    inv = parsed.invoice
    assert inv.allowances_charges[0].amount == Decimal("50.00")
    assert inv.lines[0].unit_code == "DAY"
    assert validate_invoice(inv).findings == []


def test_broken_totals_fire_the_matching_rules():
    broken = CII.replace(
        b"<ram:GrandTotalAmount>1096.50", b"<ram:GrandTotalAmount>1100.00"
    ).replace(b"<ram:BasisAmount>650.00", b"<ram:BasisAmount>600.00")
    report = validate_invoice(parse_document(broken).invoice)
    assert {"BR-CO-15", "BR-CO-16", "BR-S-08", "BR-CO-17"} <= _rules(report)
    assert not report.valid
    ubl_broken = UBL.replace(
        b'<cbc:TaxExclusiveAmount currencyID="EUR">450.00',
        b'<cbc:TaxExclusiveAmount currencyID="EUR">500.00',
    )
    assert "BR-CO-13" in _rules(validate_invoice(parse_document(ubl_broken).invoice))


def test_french_identifier_checks():
    inv = parse_document(CII).invoice
    inv.seller.siren = "732829321"
    inv.buyer.vat_id = "FR99542107651"
    rules = _rules(validate_invoice(inv))
    assert {"FR-SIREN", "FR-VAT"} <= rules


def test_generate_then_parse_round_trips():
    inv = parse_document(CII).invoice
    again = parse_document(generate_cii(inv, Profile.EN16931)).invoice
    assert again == inv
    assert validate_invoice(again).findings == []


def test_facturx_pdf_round_trip():
    inv = parse_document(UBL).invoice
    pdf = build_facturx_pdf(
        generate_cii(inv), lines=["Invoice F2026-0043"], conformance="EN 16931", title="t"
    )
    parsed = parse_document(pdf)
    assert parsed.format == "factur-x"
    assert parsed.attachment_name == "factur-x.xml"
    assert parsed.profile == Profile.EN16931
    assert parsed.invoice.number == "F2026-0043"
    assert parsed.invoice.totals.due_payable == Decimal("540.00")


def test_attachment_inside_compressed_object_stream():
    xml = zlib.compress(CII)
    header = b"1 0 "
    objstm = zlib.compress(
        header + b"<< /Type /Filespec /F (factur-x.xml) /EF << /F 3 0 R >> /AFRelationship /Data >>"
    )
    pdf = (
        b"%%PDF-1.7\n4 0 obj\n"
        b"<< /Type /ObjStm /N 1 /First %d /Filter /FlateDecode /Length %d >>\nstream\n"
        % (len(header), len(objstm))
        + objstm
        + b"\nendstream\nendobj\n3 0 obj\n"
        + b"<< /Type /EmbeddedFile /Filter /FlateDecode /Length 3 0 R >>\nstream\n"
        + xml
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    parsed = parse_document(pdf)
    assert parsed.format == "factur-x"
    assert parsed.invoice.number == "F2026-0042"


def test_doctype_is_refused():
    with pytest.raises(EInvoiceError):
        parse_document(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>')


def test_extraction_result_maps_to_the_model():
    result = {
        "invoice_number": {"value": "FA-17"},
        "issue_date": {"value": "15/09/2026"},
        "currency": {"value": "eur"},
        "seller": {
            "name": {"value": "Atelier Numérique SAS"},
            "siren": {"value": "732 829 320"},
            "country_code": {"value": "fr"},
        },
        "lines": [
            {
                "description": {"value": "Conseil"},
                "quantity": {"value": 3},
                "unit": {"value": "h"},
                "unit_price": {"value": "150,00"},
                "vat_rate": {"value": 20},
            }
        ],
        "total_without_vat": {"amount": "450.00", "currency": "EUR"},
        "total_with_vat": {"amount": "540.00", "currency": "EUR"},
    }
    inv = extraction.invoice_from_extraction(result)
    assert inv.issue_date.isoformat() == "2026-09-15"
    assert (inv.seller.siren, inv.seller.address.country_code) == ("732829320", "FR")
    line = inv.lines[0]
    assert (line.unit_code, line.net_price, line.net_amount, line.vat_category) == (
        "HUR",
        Decimal("150.00"),
        Decimal("450.00"),
        "S",
    )
    assert inv.totals.due_payable == Decimal("540.00")


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(einvoice_api.router)
    return TestClient(app)


def test_api_parse_validate_generate(client):
    res = client.post(
        "/v1/documents/einvoice/parse", files={"file": ("inv.xml", CII, "application/xml")}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["format"] == "cii"
    assert body["validation"]["valid"] is True

    invoice = copy.deepcopy(body["invoice"])
    invoice["totals"]["grand_total"] = "1000.00"
    res = client.post("/v1/documents/einvoice/validate", json={"invoice": invoice})
    assert "BR-CO-15" in {f["rule"] for f in res.json()["findings"]}

    res = client.post(
        "/v1/documents/einvoice/generate", json={"invoice": body["invoice"], "output": "pdf"}
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.headers["x-einvoice-errors"] == "0"
    assert client.post(
        "/v1/documents/einvoice/validate", files={"file": ("i.pdf", res.content, "application/pdf")}
    ).json()["valid"]


def test_api_extract_plain_pdf_uses_the_model(client, monkeypatch):
    seen = {}

    async def fake_run(data, **kwargs):
        seen.update(kwargs)
        return {
            "model_profile": "nuextract3",
            "latency_ms": 812,
            "result": {"invoice_number": {"value": "FA-9"}},
        }

    monkeypatch.setattr(extraction, "run_extraction", fake_run)
    plain = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
    res = client.post(
        "/v1/documents/einvoice/extract",
        files={"file": ("scan.pdf", plain, "application/pdf")},
        data={"deployment": "nuextract3"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["source"] == "extraction"
    assert body["invoice"]["number"] == "FA-9"
    assert seen["deployment"] == "nuextract3"
    assert "BR-06" in {f["rule"] for f in body["validation"]["findings"]}
