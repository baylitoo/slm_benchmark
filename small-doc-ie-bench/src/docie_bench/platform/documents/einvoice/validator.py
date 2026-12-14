"""A practical subset of the EN 16931 business rules, plus French identifier checks.

Rule ids ``BR-*`` / ``BR-CO-*`` / ``BR-<cat>-*`` / ``BR-DEC-*`` follow EN 16931-1
and its CEN validation artefacts. ``FR-*`` and ``PAY-*`` are this platform's own
checks (SIREN/SIRET/VAT key, IBAN) and are named so they are never mistaken for
official rules. Amounts compare after half-up rounding to 2 decimals.
"""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from docie_bench.platform.documents.einvoice.model import (
    Invoice,
    Profile,
    money,
    profile_from_guideline,
)

Severity = Literal["error", "warning"]
ZERO = Decimal("0")
TOLERANCE = Decimal("0.01")
_ZERO_RATE_CATEGORIES = {"Z", "E", "AE", "K", "G", "O"}


class Finding(BaseModel):
    rule: str
    severity: Severity
    field: str | None = None
    message: str
    message_fr: str


class ValidationReport(BaseModel):
    profile: Profile
    valid: bool
    errors: int
    warnings: int
    findings: list[Finding]


def luhn_ok(digits: str) -> bool:
    total = 0
    for index, ch in enumerate(reversed(digits)):
        n = int(ch)
        if index % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def siren_ok(value: str) -> bool:
    return bool(re.fullmatch(r"\d{9}", value)) and luhn_ok(value)


def siret_ok(value: str) -> bool:
    if not re.fullmatch(r"\d{14}", value):
        return False
    if value.startswith("356000000"):  # La Poste establishments: digit sum divisible by 5
        return sum(int(c) for c in value) % 5 == 0
    return luhn_ok(value)


def fr_vat_key(siren: str) -> str:
    return f"{(12 + 3 * (int(siren) % 97)) % 97:02d}"


def iban_ok(value: str) -> bool:
    iban = value.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def _amount_text(value: Decimal | None) -> str:
    return "-" if value is None else f"{value:.2f}"


class _Collector:
    def __init__(self) -> None:
        self.findings: list[Finding] = []

    def add(
        self, rule: str, field: str | None, en: str, fr: str, severity: Severity = "error"
    ) -> None:
        self.findings.append(
            Finding(rule=rule, severity=severity, field=field, message=en, message_fr=fr)
        )

    def require(self, rule: str, field: str, value: object, en: str, fr: str) -> None:
        if value is None or (isinstance(value, str) and not value.strip()):
            self.add(rule, field, f"{en} ({field}) is missing.", f"{fr} ({field}) est absent(e).")

    def equal(
        self, rule: str, field: str, actual: Decimal | None, expected: Decimal, en: str, fr: str
    ) -> None:
        if actual is None:
            return
        if abs(money(actual) - money(expected)) > TOLERANCE / 2:
            want = _amount_text(money(expected))
            self.add(
                rule,
                field,
                f"{en}: {field} is {_amount_text(actual)}, expected {want}.",
                f"{fr} : {field} vaut {_amount_text(actual)}, attendu {want}.",
            )


def validate_invoice(invoice: Invoice, profile: Profile | None = None) -> ValidationReport:
    profile = profile or profile_from_guideline(invoice.guideline_id) or Profile.EN16931
    c = _Collector()
    minimum = profile is Profile.MINIMUM
    with_lines = profile not in (Profile.MINIMUM, Profile.BASIC_WL)
    t = invoice.totals

    # --- mandatory content (BR-01..BR-16, BR-21..BR-27) ---------------------
    c.require(
        "BR-01",
        "BT-24",
        invoice.guideline_id,
        "Specification identifier",
        "Identifiant de spécification",
    )
    c.require("BR-02", "BT-1", invoice.number, "Invoice number", "Numéro de facture")
    c.require("BR-03", "BT-2", invoice.issue_date, "Invoice issue date", "Date d'émission")
    c.require("BR-04", "BT-3", invoice.type_code, "Invoice type code", "Code type de facture")
    c.require("BR-05", "BT-5", invoice.currency, "Invoice currency code", "Code devise")
    c.require("BR-06", "BT-27", invoice.seller.name, "Seller name", "Nom du vendeur")
    c.require("BR-07", "BT-44", invoice.buyer.name, "Buyer name", "Nom de l'acheteur")
    c.require(
        "BR-09",
        "BT-40",
        invoice.seller.address.country_code,
        "Seller country code",
        "Code pays du vendeur",
    )
    if not minimum:
        seller_addr = invoice.seller.address
        if not any((seller_addr.line1, seller_addr.city, seller_addr.postcode)):
            c.add(
                "BR-08",
                "BG-5",
                "Seller postal address (BG-5) is missing.",
                "Adresse postale du vendeur (BG-5) absente.",
            )
        buyer_addr = invoice.buyer.address
        if not any(
            (buyer_addr.line1, buyer_addr.city, buyer_addr.postcode, buyer_addr.country_code)
        ):
            c.add(
                "BR-10",
                "BG-8",
                "Buyer postal address (BG-8) is missing.",
                "Adresse postale de l'acheteur (BG-8) absente.",
            )
        c.require(
            "BR-11",
            "BT-55",
            buyer_addr.country_code,
            "Buyer country code",
            "Code pays de l'acheteur",
        )
        c.require(
            "BR-12",
            "BT-106",
            t.line_total,
            "Sum of invoice line net amounts",
            "Somme des montants nets des lignes",
        )
    c.require(
        "BR-13", "BT-109", t.tax_basis_total, "Invoice total amount without VAT", "Montant total HT"
    )
    c.require(
        "BR-14", "BT-112", t.grand_total, "Invoice total amount with VAT", "Montant total TTC"
    )
    c.require("BR-15", "BT-115", t.due_payable, "Amount due for payment", "Montant net à payer")
    if invoice.currency and not re.fullmatch(r"[A-Z]{3}", invoice.currency):
        c.add(
            "BR-CL-04",
            "BT-5",
            f"Currency code {invoice.currency!r} is not ISO 4217.",
            f"Le code devise {invoice.currency!r} n'est pas ISO 4217.",
        )
    if invoice.type_code and not re.fullmatch(r"\d{3}", invoice.type_code):
        c.add(
            "BR-CL-01",
            "BT-3",
            f"Invoice type code {invoice.type_code!r} is not a UNTDID 1001 code.",
            f"Le code type {invoice.type_code!r} n'est pas un code UNTDID 1001.",
        )
    seller = invoice.seller
    if not (seller.siret or seller.siren or seller.vat_id):
        c.add(
            "BR-CO-26",
            "BT-29",
            "Seller needs an identifier (BT-29), legal registration (BT-30) or VAT id (BT-31).",
            "Le vendeur doit avoir un identifiant (BT-29), un numéro d'immatriculation "
            "(BT-30) ou un n° de TVA (BT-31).",
        )
    for party_field, vat_id in (("BT-31", seller.vat_id), ("BT-48", invoice.buyer.vat_id)):
        if vat_id and not re.fullmatch(r"[A-Z]{2}[0-9A-Za-z+*.]{2,13}", vat_id.replace(" ", "")):
            c.add(
                "BR-CO-09",
                party_field,
                f"VAT identifier {vat_id!r} must start with an ISO country code.",
                f"Le n° de TVA {vat_id!r} doit commencer par un code pays ISO.",
            )

    if with_lines:
        if not invoice.lines:
            c.add(
                "BR-16",
                "BG-25",
                "The invoice has no line (BG-25).",
                "La facture n'a aucune ligne (BG-25).",
            )
        for index, line in enumerate(invoice.lines, start=1):
            where = f"line {line.line_id or index}"
            where_fr = f"ligne {line.line_id or index}"
            for rule, field, value, en, fr in (
                ("BR-21", "BT-126", line.line_id, "Line identifier", "Identifiant de ligne"),
                ("BR-22", "BT-129", line.quantity, "Invoiced quantity", "Quantité facturée"),
                ("BR-23", "BT-130", line.unit_code, "Unit of measure", "Unité de mesure"),
                ("BR-24", "BT-131", line.net_amount, "Line net amount", "Montant net de ligne"),
                ("BR-25", "BT-153", line.name, "Item name", "Nom de l'article"),
                ("BR-26", "BT-146", line.net_price, "Item net price", "Prix net"),
            ):
                c.require(rule, field, value, f"{where}: {en}", f"{where_fr} : {fr}")
            if line.net_price is not None and line.net_price < ZERO:
                c.add(
                    "BR-27",
                    "BT-146",
                    f"{where}: item net price is negative.",
                    f"{where_fr} : le prix net est négatif.",
                )
            category = (line.vat_category or "").upper()
            if not category:
                c.add(
                    "BR-CO-04",
                    "BT-151",
                    f"{where}: VAT category code is missing.",
                    f"{where_fr} : code de catégorie TVA absent.",
                )
            elif category == "S" and line.vat_rate is not None and line.vat_rate <= ZERO:
                c.add(
                    "BR-S-05",
                    "BT-152",
                    f"{where}: standard-rated line needs a VAT rate above 0.",
                    f"{where_fr} : une ligne au taux normal doit avoir un taux de TVA > 0.",
                )
            elif category in _ZERO_RATE_CATEGORIES and line.vat_rate not in (None, ZERO):
                c.add(
                    f"BR-{category}-05",
                    "BT-152",
                    f"{where}: category {category} requires a VAT rate of 0.",
                    f"{where_fr} : la catégorie {category} impose un taux de TVA de 0.",
                )
            if (
                line.quantity is not None
                and line.net_price is not None
                and line.net_amount is not None
            ):
                base = line.base_quantity or Decimal("1")
                if base != ZERO:
                    expected = (
                        line.quantity * line.net_price / base
                        - line.allowance_amount
                        + line.charge_amount
                    )
                    if abs(money(line.net_amount) - money(expected)) > TOLERANCE:
                        c.add(
                            "LINE-CALC",
                            "BT-131",
                            f"{where}: net amount {_amount_text(line.net_amount)} differs "
                            f"from quantity x price = {_amount_text(money(expected))}.",
                            f"{where_fr} : montant net {_amount_text(line.net_amount)} "
                            f"différent de quantité x prix = {_amount_text(money(expected))}.",
                            severity="warning",
                        )

    # --- totals arithmetic (BR-CO-10..17) -----------------------------------
    allowances = sum((ac.amount for ac in invoice.allowances_charges if not ac.charge), ZERO)
    charges = sum((ac.amount for ac in invoice.allowances_charges if ac.charge), ZERO)
    if with_lines and invoice.lines and all(line.net_amount is not None for line in invoice.lines):
        line_sum = sum((line.net_amount or ZERO for line in invoice.lines), ZERO)
        c.equal(
            "BR-CO-10",
            "BT-106",
            t.line_total,
            line_sum,
            "Sum of line net amounts",
            "Somme des montants nets de ligne",
        )
    if invoice.allowances_charges or t.allowance_total is not None:
        c.equal(
            "BR-CO-11",
            "BT-107",
            t.allowance_total,
            allowances,
            "Sum of document allowances",
            "Somme des remises",
        )
    if invoice.allowances_charges or t.charge_total is not None:
        c.equal(
            "BR-CO-12",
            "BT-108",
            t.charge_total,
            charges,
            "Sum of document charges",
            "Somme des frais",
        )
    if t.line_total is not None:
        expected_basis = t.line_total - (t.allowance_total or ZERO) + (t.charge_total or ZERO)
        c.equal(
            "BR-CO-13", "BT-109", t.tax_basis_total, expected_basis, "Total without VAT", "Total HT"
        )
    if invoice.vat_breakdown and all(row.tax_amount is not None for row in invoice.vat_breakdown):
        vat_sum = sum((row.tax_amount or ZERO for row in invoice.vat_breakdown), ZERO)
        c.equal("BR-CO-14", "BT-110", t.tax_total, vat_sum, "Total VAT", "Total TVA")
    if t.tax_basis_total is not None:
        c.equal(
            "BR-CO-15",
            "BT-112",
            t.grand_total,
            t.tax_basis_total + (t.tax_total or ZERO),
            "Total with VAT",
            "Total TTC",
        )
    if t.grand_total is not None:
        expected_due = t.grand_total - (t.prepaid or ZERO) + (t.rounding or ZERO)
        c.equal("BR-CO-16", "BT-115", t.due_payable, expected_due, "Amount due", "Net à payer")

    # --- VAT breakdown (BR-CO-17, BR-CO-18, BR-<cat>-08) ---------------------
    if not minimum and not invoice.vat_breakdown:
        c.add(
            "BR-CO-18",
            "BG-23",
            "The invoice has no VAT breakdown (BG-23).",
            "La facture n'a pas de ventilation de TVA (BG-23).",
        )
    for row in invoice.vat_breakdown:
        if row.basis_amount is not None and row.rate is not None:
            expected = row.basis_amount * row.rate / Decimal("100")
            label = f"VAT {row.category or '?'} {row.rate.normalize()}%"
            c.equal(
                "BR-CO-17",
                "BT-117",
                row.tax_amount,
                expected,
                f"{label}: tax amount",
                f"{label} : montant de TVA",
            )
    if with_lines and invoice.lines and invoice.vat_breakdown:
        bases: dict[tuple[str, Decimal], Decimal] = defaultdict(lambda: ZERO)
        for line in invoice.lines:
            group = ((line.vat_category or "S").upper(), money(line.vat_rate or ZERO))
            bases[group] += line.net_amount or ZERO
        for ac in invoice.allowances_charges:
            group = ((ac.vat_category or "S").upper(), money(ac.vat_rate or ZERO))
            bases[group] += ac.amount if ac.charge else -ac.amount
        declared = {
            ((row.category or "S").upper(), money(row.rate or ZERO)): row
            for row in invoice.vat_breakdown
        }
        for (category, rate), basis in bases.items():
            match_row = declared.get((category, rate))
            label = f"{category} {rate.normalize()}%"
            if match_row is None:
                c.add(
                    f"BR-{category}-01",
                    "BG-23",
                    f"Lines at VAT {label} have no matching VAT breakdown.",
                    f"Les lignes à TVA {label} n'ont pas de ventilation correspondante.",
                )
                continue
            c.equal(
                f"BR-{category}-08",
                "BT-116",
                match_row.basis_amount,
                basis,
                f"VAT {label}: taxable amount",
                f"TVA {label} : base imposable",
            )

    # --- decimals (BR-DEC-*) -------------------------------------------------
    for rule, field, value in (
        ("BR-DEC-09", "BT-106", t.line_total),
        ("BR-DEC-12", "BT-109", t.tax_basis_total),
        ("BR-DEC-13", "BT-110", t.tax_total),
        ("BR-DEC-14", "BT-112", t.grand_total),
        ("BR-DEC-18", "BT-115", t.due_payable),
        *(("BR-DEC-19", "BT-116", row.basis_amount) for row in invoice.vat_breakdown),
        *(("BR-DEC-20", "BT-117", row.tax_amount) for row in invoice.vat_breakdown),
        *(("BR-DEC-23", "BT-131", line.net_amount) for line in invoice.lines),
    ):
        if value is not None and value != money(value):
            c.add(
                rule,
                field,
                f"{field} {value} has more than 2 decimals.",
                f"{field} {value} a plus de 2 décimales.",
            )

    # --- payment and dates ---------------------------------------------------
    pay = invoice.payment
    if t.due_payable is not None and t.due_payable > ZERO and not (pay.due_date or pay.terms):
        c.add(
            "BR-CO-25",
            "BT-9",
            "A positive amount due needs a payment due date (BT-9) or payment terms (BT-20).",
            "Un montant dû positif exige une date d'échéance (BT-9) "
            "ou des conditions de paiement (BT-20).",
        )
    if pay.due_date and invoice.issue_date and pay.due_date < invoice.issue_date:
        c.add(
            "DATE-01",
            "BT-9",
            "Payment due date is before the issue date.",
            "La date d'échéance précède la date d'émission.",
            severity="warning",
        )
    if pay.iban and not iban_ok(pay.iban):
        c.add(
            "PAY-IBAN",
            "BT-84",
            f"IBAN {pay.iban} fails the ISO 13616 check digits.",
            f"L'IBAN {pay.iban} a une clé de contrôle invalide (ISO 13616).",
        )

    # --- French identifiers ----------------------------------------------------
    for role, role_fr, party, fields in (
        ("Seller", "vendeur", invoice.seller, ("BT-30", "BT-29", "BT-31")),
        ("Buyer", "acheteur", invoice.buyer, ("BT-47", "BT-46", "BT-48")),
    ):
        siren = (party.siren or "").replace(" ", "")
        siret = (party.siret or "").replace(" ", "")
        if siren and not siren_ok(siren):
            c.add(
                "FR-SIREN",
                fields[0],
                f"{role} SIREN {party.siren} is not 9 digits with a valid Luhn key.",
                f"Le SIREN du {role_fr} {party.siren} n'est pas valide (9 chiffres, clé de Luhn).",
            )
        if siret and not siret_ok(siret):
            c.add(
                "FR-SIRET",
                fields[1],
                f"{role} SIRET {party.siret} is not 14 digits with a valid Luhn key.",
                f"Le SIRET du {role_fr} {party.siret} n'est pas valide (14 chiffres, clé de Luhn).",
            )
        elif siret and siren and not siret.startswith(siren):
            c.add(
                "FR-SIRET",
                fields[1],
                f"{role} SIRET {party.siret} does not start with SIREN {party.siren}.",
                f"Le SIRET du {role_fr} ne commence pas par son SIREN.",
            )
        vat = (party.vat_id or "").replace(" ", "").upper()
        if vat.startswith("FR"):
            match = re.fullmatch(r"FR([0-9A-Z]{2})(\d{9})", vat)
            if not match:
                c.add(
                    "FR-VAT",
                    fields[2],
                    f"{role} French VAT id {party.vat_id} is not FR + 2-character key + SIREN.",
                    f"Le n° de TVA du {role_fr} {party.vat_id} n'a pas la forme FR + clé + SIREN.",
                )
            else:
                key, vat_siren = match[1], match[2]
                if key.isdigit() and key != fr_vat_key(vat_siren):
                    c.add(
                        "FR-VAT",
                        fields[2],
                        f"{role} French VAT id {party.vat_id}: key {key} does not match "
                        f"SIREN {vat_siren} (expected {fr_vat_key(vat_siren)}).",
                        f"N° de TVA du {role_fr} {party.vat_id} : la clé {key} ne correspond "
                        f"pas au SIREN (attendu {fr_vat_key(vat_siren)}).",
                    )
                if siren and vat_siren != siren:
                    c.add(
                        "FR-VAT",
                        fields[2],
                        f"{role} VAT id embeds SIREN {vat_siren}, not {siren}.",
                        f"Le n° de TVA du {role_fr} contient le SIREN {vat_siren}, pas {siren}.",
                        severity="warning",
                    )
        domestic = (party.address.country_code or "").upper() == "FR"
        if domestic and not (siren or siret):
            c.add(
                "FR-ID",
                fields[0],
                f"{role} SIREN is missing; French e-invoicing requires it "
                "for domestic B2B invoices.",
                f"SIREN du {role_fr} absent : obligatoire pour la facturation "
                "électronique B2B domestique.",
                severity="warning",
            )

    errors = sum(1 for f in c.findings if f.severity == "error")
    return ValidationReport(
        profile=profile,
        valid=errors == 0,
        errors=errors,
        warnings=len(c.findings) - errors,
        findings=c.findings,
    )
