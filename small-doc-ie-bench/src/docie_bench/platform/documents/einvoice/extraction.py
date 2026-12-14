"""Plain PDF invoice -> EN 16931 model, through the platform's structured extraction."""

from __future__ import annotations

import re
import tempfile
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from docie_bench.platform.documents.einvoice.model import (
    GUIDELINE_IDS,
    Address,
    Invoice,
    InvoiceLine,
    Party,
    Payment,
    Profile,
    Totals,
    VatBreakdown,
    money,
)
from docie_bench.platform.documents.einvoice.xmlutil import parse_date


def _f(name: str, type_: str, description: str) -> dict[str, Any]:
    return {"name": name, "type": type_, "description": description}


def _party_fields(role: str) -> list[dict[str, Any]]:
    return [
        _f("name", "string", f"{role} legal or trading name"),
        _f("siren", "string", f"{role} SIREN (9 digits)"),
        _f("siret", "string", f"{role} SIRET (14 digits)"),
        _f("vat_id", "string", f"{role} intra-community VAT number, e.g. FR12345678901"),
        _f("street", "string", f"{role} street address line"),
        _f("postcode", "string", f"{role} postal code"),
        _f("city", "string", f"{role} city"),
        _f("country_code", "string", f"{role} ISO 3166-1 alpha-2 country code, e.g. FR"),
    ]


EN16931_DYNAMIC_SCHEMA: dict[str, Any] = {
    "document_type": "en16931_invoice",
    "fields": [
        _f("invoice_number", "string", "Invoice number"),
        _f("issue_date", "date", "Invoice issue date"),
        _f("due_date", "date", "Payment due date"),
        _f("credit_note", "string", "'yes' if the document is a credit note (avoir), else 'no'"),
        _f("currency", "string", "ISO 4217 currency code, e.g. EUR"),
        _f("buyer_reference", "string", "Buyer reference or purchase order number"),
        {
            "name": "seller",
            "type": "object",
            "description": "Supplier issuing the invoice",
            "fields": _party_fields("Seller"),
        },
        {
            "name": "buyer",
            "type": "object",
            "description": "Customer being invoiced",
            "fields": _party_fields("Buyer"),
        },
        {
            "name": "lines",
            "type": "list",
            "description": "Invoice lines",
            "fields": [
                _f("description", "string", "Item name or description"),
                _f("quantity", "number", "Invoiced quantity"),
                _f("unit", "string", "Unit of measure as printed"),
                _f("unit_price", "number", "Net unit price excluding VAT"),
                _f("net_amount", "number", "Line total excluding VAT"),
                _f("vat_rate", "number", "VAT rate in percent, e.g. 20"),
            ],
        },
        {
            "name": "vat_breakdown",
            "type": "list",
            "description": "VAT summary per rate",
            "fields": [
                _f("vat_rate", "number", "VAT rate in percent"),
                _f("taxable_amount", "number", "Taxable base excluding VAT for this rate"),
                _f("vat_amount", "number", "VAT amount for this rate"),
            ],
        },
        _f("total_without_vat", "money", "Total excluding VAT (HT)"),
        _f("total_vat", "money", "Total VAT"),
        _f("total_with_vat", "money", "Total including VAT (TTC)"),
        _f("prepaid_amount", "money", "Amount already paid"),
        _f("amount_due", "money", "Amount due for payment"),
        _f("payment_terms", "string", "Payment terms text"),
        _f("iban", "string", "Payee IBAN"),
        _f("bic", "string", "Payee BIC"),
    ],
}

# Units printed on French invoices -> UN/ECE recommendation 20 codes.
_UNITS = {
    "h": "HUR",
    "heure": "HUR",
    "heures": "HUR",
    "hour": "HUR",
    "hours": "HUR",
    "j": "DAY",
    "jour": "DAY",
    "jours": "DAY",
    "day": "DAY",
    "days": "DAY",
    "kg": "KGM",
    "g": "GRM",
    "l": "LTR",
    "m": "MTR",
    "m2": "MTK",
    "m3": "MTQ",
    "mois": "MON",
    "month": "MON",
    "forfait": "C62",
    "u": "C62",
    "unité": "C62",
    "unite": "C62",
    "pce": "C62",
    "pc": "C62",
    "piece": "C62",
    "pièce": "C62",
}


def _value(field: Any) -> Any:
    """Unwrap ``{"value": ...}`` / ``{"amount": ...}`` extraction leaves."""
    if isinstance(field, dict):
        if "value" in field:
            return field["value"]
        if "amount" in field:
            return field["amount"]
    return field


def _str(field: Any) -> str | None:
    value = _value(field)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _num(field: Any) -> Decimal | None:
    value = _value(field)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        return Decimal(str(value))
    cleaned = re.sub(r"[^\d,.\-]", "", str(value))
    if "," in cleaned and "." in cleaned:
        cleaned = (
            cleaned.replace(".", "").replace(",", ".")
            if cleaned.rfind(",") > cleaned.rfind(".")
            else cleaned.replace(",", "")
        )
    else:
        cleaned = cleaned.replace(",", ".")
    try:
        return Decimal(cleaned) if cleaned not in ("", "-", ".") else None
    except InvalidOperation:
        return None


def _date(field: Any) -> date | None:
    value = _str(field)
    if not value:
        return None
    parsed = parse_date(value)
    if parsed:
        return parsed
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", value)
    if match:
        try:
            return date(int(match[3]), int(match[2]), int(match[1]))
        except ValueError:
            return None
    return None


def _digits(field: Any) -> str | None:
    value = _str(field)
    return re.sub(r"\s", "", value) if value else None


def _party(raw: Any) -> Party:
    raw = raw if isinstance(raw, dict) else {}
    country = _str(raw.get("country_code"))
    return Party(
        name=_str(raw.get("name")),
        siren=_digits(raw.get("siren")),
        siret=_digits(raw.get("siret")),
        vat_id=_digits(raw.get("vat_id")),
        address=Address(
            line1=_str(raw.get("street")),
            postcode=_str(raw.get("postcode")),
            city=_str(raw.get("city")),
            country_code=country.upper()[:2] if country else None,
        ),
    )


def _category(rate: Decimal | None) -> str:
    return "S" if rate is None or rate > 0 else "Z"


def invoice_from_extraction(result: dict[str, Any]) -> Invoice:
    """Map one extraction result (shaped by ``EN16931_DYNAMIC_SCHEMA``) to the model."""
    lines: list[InvoiceLine] = []
    for index, raw in enumerate(result.get("lines") or [], start=1):
        if not isinstance(raw, dict):
            continue
        unit = (_str(raw.get("unit")) or "").lower().rstrip(".")
        rate = _num(raw.get("vat_rate"))
        qty = _num(raw.get("quantity"))
        price = _num(raw.get("unit_price"))
        net = _num(raw.get("net_amount"))
        if net is None and qty is not None and price is not None:
            net = money(qty * price)
        lines.append(
            InvoiceLine(
                line_id=str(index),
                name=_str(raw.get("description")),
                quantity=qty if qty is not None else (Decimal("1") if net is not None else None),
                unit_code=_UNITS.get(unit, "C62"),
                net_price=price
                if price is not None
                else (net if qty in (None, Decimal("1")) else None),
                net_amount=net,
                vat_category=_category(rate),
                vat_rate=rate,
            )
        )
    vat = [
        VatBreakdown(
            category=_category(_num(row.get("vat_rate"))),
            rate=_num(row.get("vat_rate")),
            basis_amount=_num(row.get("taxable_amount")),
            tax_amount=_num(row.get("vat_amount")),
        )
        for row in result.get("vat_breakdown") or []
        if isinstance(row, dict)
    ]
    currency = _str(result.get("currency"))
    total_ht = _num(result.get("total_without_vat"))
    due = _num(result.get("amount_due"))
    total_ttc = _num(result.get("total_with_vat"))
    line_total = (
        sum((line.net_amount or Decimal("0") for line in lines), Decimal("0"))
        if lines
        else total_ht
    )
    credit = (_str(result.get("credit_note")) or "").lower() in ("yes", "oui", "true")
    return Invoice(
        guideline_id=GUIDELINE_IDS[Profile.EN16931],
        number=_str(result.get("invoice_number")),
        issue_date=_date(result.get("issue_date")),
        type_code="381" if credit else "380",
        currency=(currency or "EUR").upper()[:3],
        buyer_reference=_str(result.get("buyer_reference")),
        seller=_party(result.get("seller")),
        buyer=_party(result.get("buyer")),
        lines=lines,
        vat_breakdown=vat,
        totals=Totals(
            line_total=line_total,
            tax_basis_total=total_ht,
            tax_total=_num(result.get("total_vat")),
            grand_total=total_ttc,
            prepaid=_num(result.get("prepaid_amount")),
            due_payable=due if due is not None else total_ttc,
        ),
        payment=Payment(
            means_code="58" if _str(result.get("iban")) else None,
            iban=_digits(result.get("iban")),
            bic=_str(result.get("bic")),
            terms=_str(result.get("payment_terms")),
            due_date=_date(result.get("due_date")),
        ),
    )


async def run_extraction(
    data: bytes,
    *,
    filename: str,
    deployment: str | None,
    model_profile: str | None,
    ocr_backend: str | None,
    language: str | None,
) -> dict[str, Any]:
    """Run the dynamic-schema extraction on ``data``; returns the ExtractionResponse dict."""
    from docie_bench.extract.service import ExtractionService
    from docie_bench.serving.profile_resolver import resolve_extraction_profile
    from docie_bench.settings import get_settings

    profile = resolve_extraction_profile(deployment=deployment, model_profile=model_profile)
    suffix = Path(filename).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = Path(tmp.name)
    try:
        response = await ExtractionService(profile).extract_from_file(
            path=path,
            ocr_backend_name=ocr_backend or get_settings().default_ocr_backend,
            schema_name="en16931_invoice",
            schema_mode="dynamic",
            dynamic_schema=EN16931_DYNAMIC_SCHEMA,
            language=language,
            metadata={"source": "einvoice", "filename": filename},
        )
    finally:
        path.unlink(missing_ok=True)
    return response.model_dump(mode="json")
