from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from docie_bench.agents.pii import _iban_ok, _luhn_ok, analyze

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "generate_platform_samples", ROOT / "scripts" / "generate_platform_samples.py"
)
assert _spec
assert _spec.loader
gen = importlib.util.module_from_spec(_spec)
sys.modules["generate_platform_samples"] = gen
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def pack() -> dict[str, bytes]:
    files: dict[str, bytes] = gen.build(gen.DEFAULT_SEED)
    return files


def _gts(pack: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    return {name: json.loads(data) for name, data in pack.items() if name.endswith(".gt.json")}


def _pdf_pages(data: bytes) -> list[str]:
    """Text runs of each page, in stream order (the writer emits one literal string per Tj)."""
    pages = []
    for stream in re.findall(rb"stream\n(.*?)\nendstream", data, re.S):
        runs = []
        for raw in re.findall(rb"\(((?:\\.|[^\\)])*)\) Tj", stream):
            runs.append(re.sub(rb"\\(.)", rb"\1", raw).decode("cp1252"))
        pages.append("\n".join(runs))
    return pages


def test_same_seed_same_bytes_other_seed_differs(pack: dict[str, bytes]) -> None:
    assert gen.build(gen.DEFAULT_SEED) == pack
    other = gen.build(gen.DEFAULT_SEED + 1)
    assert other.keys() == pack.keys()
    assert other["invoice-fr-classic.gt.json"] != pack["invoice-fr-classic.gt.json"]


def test_committed_pack_and_public_copy_are_current(pack: dict[str, bytes]) -> None:
    out, public = ROOT / "samples" / "platform", ROOT / "frontend" / "public" / "samples"
    for name, data in pack.items():
        if name.endswith(".png"):  # Pillow/zlib versions may encode differently
            assert (out / name).read_bytes() == (public / name).read_bytes()
            continue
        assert (out / name).read_bytes() == data, (
            f"{name} is stale: run scripts/generate_platform_samples.py"
        )
        assert (public / name).read_bytes() == data
    manifest = json.loads(pack["manifest.json"])
    ts = (ROOT / "frontend" / "lib" / "samples.ts").read_text(encoding="utf-8")
    assert ts.replace("\r\n", "\n") == gen.samples_ts(manifest)
    for entry in manifest["samples"]:
        assert entry["path"] in pack
        assert entry["ground_truth"] in pack
    assert sum(len(d) for d in pack.values()) < 3 * 1024 * 1024


def test_every_pii_value_is_in_the_document_text(pack: dict[str, bytes]) -> None:
    for name, gt in _gts(pack).items():
        file_bytes = pack[gt["file"]]
        if gt["file"].endswith(".pdf"):
            assert "\f".join(_pdf_pages(file_bytes)) == gt["text"], name
        elif gt["file"].endswith(".txt"):
            assert file_bytes.decode("utf-8") == gt["text"], name
        assert gt["pii"], name
        for span in gt["pii"]:
            assert gt["text"][span["start"] : span["end"]] == span["value"], (name, span)


def test_identifiers_are_format_valid_and_detected(pack: dict[str, bytes]) -> None:
    seen: dict[str, set[str]] = {}
    for gt in _gts(pack).values():
        for span in gt["pii"]:
            seen.setdefault(span["type"], set()).add(span["value"])
        detected = {(e.type, e.value) for e in analyze(gt["text"])}
        for span in gt["pii"]:
            if span["type"] in {"EMAIL", "IBAN", "CREDIT_CARD", "NATIONAL_ID", "IP_ADDRESS"}:
                assert (span["type"], span["value"]) in detected, span
    for card in seen["CREDIT_CARD"]:
        assert _luhn_ok(card.replace(" ", ""))
        assert card.replace(" ", "") in gen.TEST_CARDS
    for iban in seen["IBAN"]:
        assert iban.startswith("FR76")
        assert _iban_ok(iban)
    for siret in seen["SIRET"]:
        digits = siret.replace(" ", "")
        assert len(digits) == 14
        assert _luhn_ok(digits)
        assert _luhn_ok(digits[:9])
    for nir in seen["NATIONAL_ID"]:
        assert len(nir) == 15
        assert int(nir[13:]) == 97 - int(nir[:13]) % 97
    for email in seen["EMAIL"]:
        assert email.endswith(("@example.fr", "@example.com"))


def test_totals_add_up(pack: dict[str, bytes]) -> None:
    def cents(value: float) -> int:
        return round(value * 100)

    gts = _gts(pack)
    for name in (
        "invoice-fr-classic.gt.json",
        "invoice-en-modern.gt.json",
        "purchase-order-fr.gt.json",
    ):
        f = gts[name]["fields"]
        for item in f["line_items"]:
            assert cents(item["total"]) == item["quantity"] * cents(item["unit_price"])
        assert cents(f["subtotal"]) == sum(cents(i["total"]) for i in f["line_items"])
        assert sum(cents(v["base"]) for v in f["vat_breakdown"]) == cents(f["subtotal"])
        assert cents(f["vat_total"]) == sum(cents(v["amount"]) for v in f["vat_breakdown"])
        assert cents(f["total"]) == cents(f["subtotal"]) + cents(f["vat_total"])
    receipt = gts["receipt-fr.gt.json"]["fields"]
    assert cents(receipt["total"]) == sum(cents(i["total"]) for i in receipt["line_items"])
    assert cents(receipt["total"]) == sum(
        cents(v["base"]) + cents(v["amount"]) for v in receipt["vat_breakdown"]
    )
    statement = gts["bank-statement-fr.gt.json"]["fields"]
    balance = cents(statement["opening_balance"])
    for tx in statement["transactions"]:
        balance += cents(tx["credit"]) - cents(tx["debit"])
        assert balance == cents(tx["balance"])
    assert balance == cents(statement["closing_balance"])
    table = gts["invoice-fr-classic.gt.json"]["tables"][0]
    assert len(table["rows"]) == len(gts["invoice-fr-classic.gt.json"]["fields"]["line_items"])


def test_bundle_segments_cover_every_page(pack: dict[str, bytes]) -> None:
    gt = _gts(pack)["bundle-5-documents.gt.json"]
    segments = gt["segments"]
    assert [s["document_type"] for s in segments] == [
        "invoice",
        "purchase_order",
        "delivery_note",
        "contract",
        "receipt",
    ]
    assert segments[0]["page_start"] == 1
    assert segments[-1]["page_end"] == gt["page_count"]
    for prev, nxt in zip(segments, segments[1:], strict=False):
        assert nxt["page_start"] == prev["page_end"] + 1
    assert len(_pdf_pages(pack["bundle-5-documents.pdf"])) == gt["page_count"]


def test_every_detected_email_is_in_the_ground_truth(pack: dict[str, bytes]) -> None:
    for name, gt in _gts(pack).items():
        labelled = {s["value"] for s in gt["pii"] if s["type"] == "EMAIL"}
        detected = {e.value for e in analyze(gt["text"]) if e.type == "EMAIL"}
        assert detected <= labelled, (name, detected - labelled)
