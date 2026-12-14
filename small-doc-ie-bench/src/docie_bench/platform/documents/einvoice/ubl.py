"""OASIS UBL 2.1 Invoice / CreditNote reader."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from decimal import Decimal

from docie_bench.platform.documents.einvoice.model import (
    Address,
    AllowanceCharge,
    Invoice,
    InvoiceLine,
    Party,
    Payment,
    Totals,
    VatBreakdown,
)
from docie_bench.platform.documents.einvoice.xmlutil import (
    EInvoiceError,
    decimal,
    local_name,
    namespace,
    parse_date,
    text,
)

CAC = "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"
CBC = "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2"
ROOT_NS = {
    "Invoice": "urn:oasis:names:specification:ubl:schema:xsd:Invoice-2",
    "CreditNote": "urn:oasis:names:specification:ubl:schema:xsd:CreditNote-2",
}
NS = {"cac": CAC, "cbc": CBC}


def is_ubl(root: ET.Element) -> bool:
    return ROOT_NS.get(local_name(root.tag)) == namespace(root.tag)


def _t(node: ET.Element | None, path: str) -> str | None:
    return None if node is None else text(node.find(path, NS))


def _d(node: ET.Element | None, path: str) -> Decimal | None:
    return decimal(_t(node, path))


def _party(node: ET.Element | None) -> Party:
    if node is None:
        return Party()
    siret = None
    for pid in node.findall("cac:PartyIdentification/cbc:ID", NS):
        if pid.get("schemeID") == "0009":
            siret = text(pid)
    siren = None
    for company in node.findall("cac:PartyLegalEntity/cbc:CompanyID", NS):
        if company.get("schemeID") in (None, "0002"):
            siren = text(company)
    vat_id = None
    for scheme in node.findall("cac:PartyTaxScheme", NS):
        if _t(scheme, "cac:TaxScheme/cbc:ID") in (None, "VAT"):
            vat_id = _t(scheme, "cbc:CompanyID")
    addr = node.find("cac:PostalAddress", NS)
    return Party(
        name=_t(node, "cac:PartyLegalEntity/cbc:RegistrationName")
        or _t(node, "cac:PartyName/cbc:Name"),
        siren=siren,
        siret=siret,
        vat_id=vat_id,
        address=Address(
            line1=_t(addr, "cbc:StreetName"),
            line2=_t(addr, "cbc:AdditionalStreetName"),
            city=_t(addr, "cbc:CityName"),
            postcode=_t(addr, "cbc:PostalZone"),
            country_code=_t(addr, "cac:Country/cbc:IdentificationCode"),
        ),
    )


def _allowance(node: ET.Element) -> AllowanceCharge:
    return AllowanceCharge(
        charge=_t(node, "cbc:ChargeIndicator") == "true",
        amount=_d(node, "cbc:Amount") or Decimal("0"),
        reason=_t(node, "cbc:AllowanceChargeReason"),
        vat_category=_t(node, "cac:TaxCategory/cbc:ID"),
        vat_rate=_d(node, "cac:TaxCategory/cbc:Percent"),
    )


def _line(node: ET.Element, credit: bool) -> InvoiceLine:
    qty = node.find("cbc:CreditedQuantity" if credit else "cbc:InvoicedQuantity", NS)
    allowance = charge = Decimal("0")
    for ac in node.findall("cac:AllowanceCharge", NS):
        parsed = _allowance(ac)
        if parsed.charge:
            charge += parsed.amount
        else:
            allowance += parsed.amount
    return InvoiceLine(
        line_id=_t(node, "cbc:ID"),
        name=_t(node, "cac:Item/cbc:Name"),
        quantity=decimal(text(qty)),
        unit_code=qty.get("unitCode") if qty is not None else None,
        net_price=_d(node, "cac:Price/cbc:PriceAmount"),
        base_quantity=_d(node, "cac:Price/cbc:BaseQuantity"),
        allowance_amount=allowance,
        charge_amount=charge,
        net_amount=_d(node, "cbc:LineExtensionAmount"),
        vat_category=_t(node, "cac:Item/cac:ClassifiedTaxCategory/cbc:ID"),
        vat_rate=_d(node, "cac:Item/cac:ClassifiedTaxCategory/cbc:Percent"),
    )


def parse_ubl(root: ET.Element) -> Invoice:
    if not is_ubl(root):
        raise EInvoiceError(f"not a UBL invoice (root element {local_name(root.tag)})")
    credit = local_name(root.tag) == "CreditNote"
    currency = _t(root, "cbc:DocumentCurrencyCode")
    tax_total = None
    vat: list[VatBreakdown] = []
    for total in root.findall("cac:TaxTotal", NS):
        amount = total.find("cbc:TaxAmount", NS)
        if amount is not None and amount.get("currencyID") in (None, currency):
            tax_total = decimal(text(amount))
        for sub in total.findall("cac:TaxSubtotal", NS):
            vat.append(
                VatBreakdown(
                    category=_t(sub, "cac:TaxCategory/cbc:ID"),
                    rate=_d(sub, "cac:TaxCategory/cbc:Percent"),
                    basis_amount=_d(sub, "cbc:TaxableAmount"),
                    tax_amount=_d(sub, "cbc:TaxAmount"),
                    exemption_reason=_t(sub, "cac:TaxCategory/cbc:TaxExemptionReason"),
                )
            )
    means = root.find("cac:PaymentMeans", NS)
    monetary = root.find("cac:LegalMonetaryTotal", NS)
    line_tag = "cac:CreditNoteLine" if credit else "cac:InvoiceLine"
    return Invoice(
        guideline_id=_t(root, "cbc:CustomizationID"),
        number=_t(root, "cbc:ID"),
        issue_date=parse_date(_t(root, "cbc:IssueDate")),
        type_code=_t(root, "cbc:CreditNoteTypeCode" if credit else "cbc:InvoiceTypeCode"),
        currency=currency,
        buyer_reference=_t(root, "cbc:BuyerReference"),
        order_reference=_t(root, "cac:OrderReference/cbc:ID"),
        note=_t(root, "cbc:Note"),
        seller=_party(root.find("cac:AccountingSupplierParty/cac:Party", NS)),
        buyer=_party(root.find("cac:AccountingCustomerParty/cac:Party", NS)),
        lines=[_line(node, credit) for node in root.findall(line_tag, NS)],
        allowances_charges=[_allowance(ac) for ac in root.findall("cac:AllowanceCharge", NS)],
        vat_breakdown=vat,
        totals=Totals(
            line_total=_d(monetary, "cbc:LineExtensionAmount"),
            allowance_total=_d(monetary, "cbc:AllowanceTotalAmount"),
            charge_total=_d(monetary, "cbc:ChargeTotalAmount"),
            tax_basis_total=_d(monetary, "cbc:TaxExclusiveAmount"),
            tax_total=tax_total,
            grand_total=_d(monetary, "cbc:TaxInclusiveAmount"),
            prepaid=_d(monetary, "cbc:PrepaidAmount"),
            rounding=_d(monetary, "cbc:PayableRoundingAmount"),
            due_payable=_d(monetary, "cbc:PayableAmount"),
        ),
        payment=Payment(
            means_code=_t(means, "cbc:PaymentMeansCode"),
            iban=_t(means, "cac:PayeeFinancialAccount/cbc:ID"),
            bic=_t(means, "cac:PayeeFinancialAccount/cac:FinancialInstitutionBranch/cbc:ID"),
            terms=_t(root, "cac:PaymentTerms/cbc:Note"),
            due_date=parse_date(_t(root, "cbc:DueDate")),
        ),
    )
