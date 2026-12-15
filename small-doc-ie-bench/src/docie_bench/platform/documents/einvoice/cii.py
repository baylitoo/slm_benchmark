"""UN/CEFACT Cross Industry Invoice (CII D16B, the Factur-X / ZUGFeRD 2 syntax): read and write."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from decimal import Decimal

from docie_bench.platform.documents.einvoice.model import (
    GUIDELINE_IDS,
    Address,
    AllowanceCharge,
    Invoice,
    InvoiceLine,
    Party,
    Payment,
    Profile,
    Totals,
    VatBreakdown,
)
from docie_bench.platform.documents.einvoice.xmlutil import (
    EInvoiceError,
    decimal,
    local_name,
    parse_date,
    text,
)

RSM = "urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100"
RAM = "urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100"
UDT = "urn:un:unece:uncefact:data:standard:UnqualifiedDataType:100"
QDT = "urn:un:unece:uncefact:data:standard:QualifiedDataType:100"
NS = {"rsm": RSM, "ram": RAM, "udt": UDT, "qdt": QDT}


def is_cii(root: ET.Element) -> bool:
    return root.tag == f"{{{RSM}}}CrossIndustryInvoice"


def _t(node: ET.Element | None, path: str) -> str | None:
    return None if node is None else text(node.find(path, NS))


def _d(node: ET.Element | None, path: str) -> Decimal | None:
    return decimal(_t(node, path))


def _party(node: ET.Element | None) -> Party:
    if node is None:
        return Party()
    siret = None
    for gid in [*node.findall("ram:GlobalID", NS), *node.findall("ram:ID", NS)]:
        if gid.get("schemeID") == "0009":
            siret = text(gid)
    vat_id = None
    for reg in node.findall("ram:SpecifiedTaxRegistration/ram:ID", NS):
        if reg.get("schemeID") == "VA":
            vat_id = text(reg)
    addr = node.find("ram:PostalTradeAddress", NS)
    return Party(
        name=_t(node, "ram:Name"),
        siren=_t(node, "ram:SpecifiedLegalOrganization/ram:ID"),
        siret=siret,
        vat_id=vat_id,
        address=Address(
            line1=_t(addr, "ram:LineOne"),
            line2=_t(addr, "ram:LineTwo"),
            city=_t(addr, "ram:CityName"),
            postcode=_t(addr, "ram:PostcodeCode"),
            country_code=_t(addr, "ram:CountryID"),
        ),
    )


def _line(item: ET.Element) -> InvoiceLine:
    settlement = item.find("ram:SpecifiedLineTradeSettlement", NS)
    allowance = charge = Decimal("0")
    if settlement is not None:
        for ac in settlement.findall("ram:SpecifiedTradeAllowanceCharge", NS):
            amount = _d(ac, "ram:ActualAmount") or Decimal("0")
            if _t(ac, "ram:ChargeIndicator/udt:Indicator") == "true":
                charge += amount
            else:
                allowance += amount
    qty = item.find("ram:SpecifiedLineTradeDelivery/ram:BilledQuantity", NS)
    return InvoiceLine(
        line_id=_t(item, "ram:AssociatedDocumentLineDocument/ram:LineID"),
        name=_t(item, "ram:SpecifiedTradeProduct/ram:Name"),
        quantity=decimal(text(qty)),
        unit_code=qty.get("unitCode") if qty is not None else None,
        net_price=_d(
            item, "ram:SpecifiedLineTradeAgreement/ram:NetPriceProductTradePrice/ram:ChargeAmount"
        ),
        base_quantity=_d(
            item, "ram:SpecifiedLineTradeAgreement/ram:NetPriceProductTradePrice/ram:BasisQuantity"
        ),
        allowance_amount=allowance,
        charge_amount=charge,
        net_amount=_d(
            settlement,
            "ram:SpecifiedTradeSettlementLineMonetarySummation/ram:LineTotalAmount",
        ),
        vat_category=_t(settlement, "ram:ApplicableTradeTax/ram:CategoryCode"),
        vat_rate=_d(settlement, "ram:ApplicableTradeTax/ram:RateApplicablePercent"),
    )


def parse_cii(root: ET.Element) -> Invoice:
    if not is_cii(root):
        raise EInvoiceError(f"not a CII invoice (root element {local_name(root.tag)})")
    doc = root.find("rsm:ExchangedDocument", NS)
    tx = root.find("rsm:SupplyChainTradeTransaction", NS)
    agreement = tx.find("ram:ApplicableHeaderTradeAgreement", NS) if tx is not None else None
    settlement = tx.find("ram:ApplicableHeaderTradeSettlement", NS) if tx is not None else None
    summation = (
        settlement.find("ram:SpecifiedTradeSettlementHeaderMonetarySummation", NS)
        if settlement is not None
        else None
    )
    currency = _t(settlement, "ram:InvoiceCurrencyCode")
    tax_total = None
    if summation is not None:
        for amount in summation.findall("ram:TaxTotalAmount", NS):
            if amount.get("currencyID") in (None, currency):
                tax_total = decimal(text(amount))
    allowances: list[AllowanceCharge] = []
    vat: list[VatBreakdown] = []
    payment = Payment()
    if settlement is not None:
        for ac in settlement.findall("ram:SpecifiedTradeAllowanceCharge", NS):
            allowances.append(
                AllowanceCharge(
                    charge=_t(ac, "ram:ChargeIndicator/udt:Indicator") == "true",
                    amount=_d(ac, "ram:ActualAmount") or Decimal("0"),
                    reason=_t(ac, "ram:Reason"),
                    vat_category=_t(ac, "ram:CategoryTradeTax/ram:CategoryCode"),
                    vat_rate=_d(ac, "ram:CategoryTradeTax/ram:RateApplicablePercent"),
                )
            )
        for tax in settlement.findall("ram:ApplicableTradeTax", NS):
            vat.append(
                VatBreakdown(
                    category=_t(tax, "ram:CategoryCode"),
                    rate=_d(tax, "ram:RateApplicablePercent"),
                    basis_amount=_d(tax, "ram:BasisAmount"),
                    tax_amount=_d(tax, "ram:CalculatedAmount"),
                    exemption_reason=_t(tax, "ram:ExemptionReason"),
                )
            )
        means = settlement.find("ram:SpecifiedTradeSettlementPaymentMeans", NS)
        terms = settlement.find("ram:SpecifiedTradePaymentTerms", NS)
        payment = Payment(
            means_code=_t(means, "ram:TypeCode"),
            iban=_t(means, "ram:PayeePartyCreditorFinancialAccount/ram:IBANID"),
            bic=_t(means, "ram:PayeeSpecifiedCreditorFinancialInstitution/ram:BICID"),
            terms=_t(terms, "ram:Description"),
            due_date=parse_date(_t(terms, "ram:DueDateDateTime/udt:DateTimeString")),
        )
    return Invoice(
        guideline_id=_t(
            root,
            "rsm:ExchangedDocumentContext/ram:GuidelineSpecifiedDocumentContextParameter/ram:ID",
        ),
        number=_t(doc, "ram:ID"),
        issue_date=parse_date(_t(doc, "ram:IssueDateTime/udt:DateTimeString")),
        type_code=_t(doc, "ram:TypeCode"),
        currency=currency,
        buyer_reference=_t(agreement, "ram:BuyerReference"),
        order_reference=_t(agreement, "ram:BuyerOrderReferencedDocument/ram:IssuerAssignedID"),
        note=_t(doc, "ram:IncludedNote/ram:Content"),
        seller=_party(
            agreement.find("ram:SellerTradeParty", NS) if agreement is not None else None
        ),
        buyer=_party(agreement.find("ram:BuyerTradeParty", NS) if agreement is not None else None),
        lines=[
            _line(item)
            for item in (
                tx.findall("ram:IncludedSupplyChainTradeLineItem", NS) if tx is not None else []
            )
        ],
        allowances_charges=allowances,
        vat_breakdown=vat,
        totals=Totals(
            line_total=_d(summation, "ram:LineTotalAmount"),
            allowance_total=_d(summation, "ram:AllowanceTotalAmount"),
            charge_total=_d(summation, "ram:ChargeTotalAmount"),
            tax_basis_total=_d(summation, "ram:TaxBasisTotalAmount"),
            tax_total=tax_total,
            grand_total=_d(summation, "ram:GrandTotalAmount"),
            prepaid=_d(summation, "ram:TotalPrepaidAmount"),
            rounding=_d(summation, "ram:RoundingAmount"),
            due_payable=_d(summation, "ram:DuePayableAmount"),
        ),
        payment=payment,
    )


# ---------------------------------------------------------------------------
# Generation (element order follows the CII D16B XSD the Factur-X schemas use)
# ---------------------------------------------------------------------------


def _fmt(value: Decimal, places: int = 2) -> str:
    return f"{value:.{places}f}"


def _qty(value: Decimal) -> str:
    out = format(value.normalize(), "f")
    return out if out not in ("", "-0") else "0"


def _sub(parent: ET.Element, tag: str, value: str | None = None, **attrs: str) -> ET.Element:
    prefix, name = tag.split(":")
    el = ET.SubElement(parent, f"{{{NS[prefix]}}}{name}", attrs)
    if value is not None:
        el.text = value
    return el


def _date(parent: ET.Element, tag: str, value: object) -> None:
    holder = _sub(parent, tag)
    _sub(holder, "udt:DateTimeString", value.strftime("%Y%m%d"), format="102")  # type: ignore[attr-defined]


def _write_party(parent: ET.Element, tag: str, party: Party) -> None:
    node = _sub(parent, tag)
    if party.siret:
        _sub(node, "ram:GlobalID", party.siret, schemeID="0009")
    if party.name:
        _sub(node, "ram:Name", party.name)
    if party.siren:
        org = _sub(node, "ram:SpecifiedLegalOrganization")
        _sub(org, "ram:ID", party.siren, schemeID="0002")
    a = party.address
    if any((a.postcode, a.line1, a.line2, a.city, a.country_code)):
        addr = _sub(node, "ram:PostalTradeAddress")
        for tag_, value in (
            ("ram:PostcodeCode", a.postcode),
            ("ram:LineOne", a.line1),
            ("ram:LineTwo", a.line2),
            ("ram:CityName", a.city),
            ("ram:CountryID", a.country_code),
        ):
            if value:
                _sub(addr, tag_, value)
    if party.vat_id:
        reg = _sub(node, "ram:SpecifiedTaxRegistration")
        _sub(reg, "ram:ID", party.vat_id, schemeID="VA")


def _write_allowance(parent: ET.Element, ac: AllowanceCharge) -> None:
    node = _sub(parent, "ram:SpecifiedTradeAllowanceCharge")
    _sub(_sub(node, "ram:ChargeIndicator"), "udt:Indicator", "true" if ac.charge else "false")
    _sub(node, "ram:ActualAmount", _fmt(ac.amount))
    if ac.reason:
        _sub(node, "ram:Reason", ac.reason)
    if ac.vat_category:
        tax = _sub(node, "ram:CategoryTradeTax")
        _sub(tax, "ram:TypeCode", "VAT")
        _sub(tax, "ram:CategoryCode", ac.vat_category)
        if ac.vat_rate is not None:
            _sub(tax, "ram:RateApplicablePercent", _qty(ac.vat_rate))


def generate_cii(invoice: Invoice, profile: Profile = Profile.EN16931) -> bytes:
    """Serialize the model as CII XML for ``profile`` (lines are omitted below BASIC)."""
    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)
    root = ET.Element(f"{{{RSM}}}CrossIndustryInvoice")
    ctx = _sub(root, "rsm:ExchangedDocumentContext")
    _sub(
        _sub(ctx, "ram:GuidelineSpecifiedDocumentContextParameter"),
        "ram:ID",
        GUIDELINE_IDS[profile],
    )

    doc = _sub(root, "rsm:ExchangedDocument")
    _sub(doc, "ram:ID", invoice.number or "")
    _sub(doc, "ram:TypeCode", invoice.type_code or "380")
    if invoice.issue_date:
        _date(doc, "ram:IssueDateTime", invoice.issue_date)
    if invoice.note:
        _sub(_sub(doc, "ram:IncludedNote"), "ram:Content", invoice.note)

    tx = _sub(root, "rsm:SupplyChainTradeTransaction")
    with_lines = profile not in (Profile.MINIMUM, Profile.BASIC_WL)
    for index, line in enumerate(invoice.lines if with_lines else [], start=1):
        item = _sub(tx, "ram:IncludedSupplyChainTradeLineItem")
        _sub(
            _sub(item, "ram:AssociatedDocumentLineDocument"),
            "ram:LineID",
            line.line_id or str(index),
        )
        _sub(_sub(item, "ram:SpecifiedTradeProduct"), "ram:Name", line.name or "")
        price = _sub(_sub(item, "ram:SpecifiedLineTradeAgreement"), "ram:NetPriceProductTradePrice")
        _sub(price, "ram:ChargeAmount", _qty(line.net_price or Decimal("0")))
        if line.base_quantity is not None:
            _sub(
                price,
                "ram:BasisQuantity",
                _qty(line.base_quantity),
                unitCode=line.unit_code or "C62",
            )
        delivery = _sub(item, "ram:SpecifiedLineTradeDelivery")
        _sub(
            delivery,
            "ram:BilledQuantity",
            _qty(line.quantity or Decimal("0")),
            unitCode=line.unit_code or "C62",
        )
        ls = _sub(item, "ram:SpecifiedLineTradeSettlement")
        tax = _sub(ls, "ram:ApplicableTradeTax")
        _sub(tax, "ram:TypeCode", "VAT")
        _sub(tax, "ram:CategoryCode", line.vat_category or "S")
        if line.vat_rate is not None:
            _sub(tax, "ram:RateApplicablePercent", _qty(line.vat_rate))
        for amount, is_charge in ((line.allowance_amount, False), (line.charge_amount, True)):
            if amount:
                _write_allowance(ls, AllowanceCharge(charge=is_charge, amount=amount))
        summ = _sub(ls, "ram:SpecifiedTradeSettlementLineMonetarySummation")
        _sub(summ, "ram:LineTotalAmount", _fmt(line.net_amount or Decimal("0")))

    agreement = _sub(tx, "ram:ApplicableHeaderTradeAgreement")
    if invoice.buyer_reference:
        _sub(agreement, "ram:BuyerReference", invoice.buyer_reference)
    _write_party(agreement, "ram:SellerTradeParty", invoice.seller)
    _write_party(agreement, "ram:BuyerTradeParty", invoice.buyer)
    if invoice.order_reference:
        _sub(
            _sub(agreement, "ram:BuyerOrderReferencedDocument"),
            "ram:IssuerAssignedID",
            invoice.order_reference,
        )
    _sub(tx, "ram:ApplicableHeaderTradeDelivery")

    settlement = _sub(tx, "ram:ApplicableHeaderTradeSettlement")
    currency = invoice.currency or "EUR"
    _sub(settlement, "ram:InvoiceCurrencyCode", currency)
    pay = invoice.payment
    if pay.iban or pay.means_code:
        means = _sub(settlement, "ram:SpecifiedTradeSettlementPaymentMeans")
        _sub(means, "ram:TypeCode", pay.means_code or "58")
        if pay.iban:
            _sub(_sub(means, "ram:PayeePartyCreditorFinancialAccount"), "ram:IBANID", pay.iban)
        if pay.bic:
            _sub(
                _sub(means, "ram:PayeeSpecifiedCreditorFinancialInstitution"), "ram:BICID", pay.bic
            )
    if profile is not Profile.MINIMUM:
        for row in invoice.vat_breakdown:
            tax = _sub(settlement, "ram:ApplicableTradeTax")
            _sub(tax, "ram:CalculatedAmount", _fmt(row.tax_amount or Decimal("0")))
            _sub(tax, "ram:TypeCode", "VAT")
            if row.exemption_reason:
                _sub(tax, "ram:ExemptionReason", row.exemption_reason)
            _sub(tax, "ram:BasisAmount", _fmt(row.basis_amount or Decimal("0")))
            _sub(tax, "ram:CategoryCode", row.category or "S")
            if row.rate is not None:
                _sub(tax, "ram:RateApplicablePercent", _qty(row.rate))
        for ac in invoice.allowances_charges:
            _write_allowance(settlement, ac)
    if pay.terms or pay.due_date:
        terms = _sub(settlement, "ram:SpecifiedTradePaymentTerms")
        if pay.terms:
            _sub(terms, "ram:Description", pay.terms)
        if pay.due_date:
            _date(terms, "ram:DueDateDateTime", pay.due_date)

    t = invoice.totals
    summ = _sub(settlement, "ram:SpecifiedTradeSettlementHeaderMonetarySummation")
    rows: list[tuple[str, Decimal | None, dict[str, str]]] = [
        ("ram:LineTotalAmount", t.line_total, {}),
        ("ram:ChargeTotalAmount", t.charge_total, {}),
        ("ram:AllowanceTotalAmount", t.allowance_total, {}),
        ("ram:TaxBasisTotalAmount", t.tax_basis_total, {}),
        ("ram:TaxTotalAmount", t.tax_total, {"currencyID": currency}),
        ("ram:RoundingAmount", t.rounding, {}),
        ("ram:GrandTotalAmount", t.grand_total, {}),
        ("ram:TotalPrepaidAmount", t.prepaid, {}),
        ("ram:DuePayableAmount", t.due_payable, {}),
    ]
    for tag, value, attrs in rows:
        if tag == "ram:LineTotalAmount" and profile is Profile.MINIMUM:
            continue
        if value is not None:
            _sub(summ, tag, _fmt(value), **attrs)
    ET.indent(root)
    out: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return out
