"""EN 16931 semantic invoice model (the subset the parsers, validator and generator share).

Business-term ids (BT-n / BG-n) are the EN 16931-1 semantic model's.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

CENT = Decimal("0.01")


def money(value: Decimal) -> Decimal:
    """Round an amount to 2 decimals, half-up (EN 16931 amounts carry 2 decimals)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


class Profile(StrEnum):
    """Factur-X / ZUGFeRD profiles, plus plain EN 16931 (UBL/CII without a profile)."""

    MINIMUM = "MINIMUM"
    BASIC_WL = "BASIC WL"
    BASIC = "BASIC"
    EN16931 = "EN16931"
    EXTENDED = "EXTENDED"


# BT-24 specification identifiers (Factur-X 1.07 / ZUGFeRD 2.3).
GUIDELINE_IDS: dict[Profile, str] = {
    Profile.MINIMUM: "urn:factur-x.eu:1p0:minimum",
    Profile.BASIC_WL: "urn:factur-x.eu:1p0:basicwl",
    Profile.BASIC: "urn:cen.eu:en16931:2017#compliant#urn:factur-x.eu:1p0:basic",
    Profile.EN16931: "urn:cen.eu:en16931:2017",
    Profile.EXTENDED: "urn:cen.eu:en16931:2017#conformant#urn:factur-x.eu:1p0:extended",
}

# Factur-X XMP fx:ConformanceLevel values.
XMP_CONFORMANCE: dict[Profile, str] = {
    Profile.MINIMUM: "MINIMUM",
    Profile.BASIC_WL: "BASIC WL",
    Profile.BASIC: "BASIC",
    Profile.EN16931: "EN 16931",
    Profile.EXTENDED: "EXTENDED",
}


def profile_from_guideline(guideline_id: str | None) -> Profile | None:
    """Most specific match first: EXTENDED and BASIC URNs embed the EN 16931 one."""
    if not guideline_id:
        return None
    gid = guideline_id.strip().lower()
    for needle, profile in (
        ("extended", Profile.EXTENDED),
        ("basicwl", Profile.BASIC_WL),
        (":basic", Profile.BASIC),
        ("minimum", Profile.MINIMUM),
        ("urn:cen.eu:en16931:2017", Profile.EN16931),
    ):
        if needle in gid:
            return profile
    return None


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line1: str | None = None  # BT-35 / BT-50
    line2: str | None = None  # BT-36 / BT-51
    city: str | None = None  # BT-37 / BT-52
    postcode: str | None = None  # BT-38 / BT-53
    country_code: str | None = None  # BT-40 / BT-55


class Party(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None  # BT-27 / BT-44
    siren: str | None = None  # BT-30 / BT-47 legal registration (scheme 0002)
    siret: str | None = None  # BT-29 / BT-46 identifier (scheme 0009)
    vat_id: str | None = None  # BT-31 / BT-48
    address: Address = Field(default_factory=Address)


class InvoiceLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_id: str | None = None  # BT-126
    name: str | None = None  # BT-153
    quantity: Decimal | None = None  # BT-129
    unit_code: str | None = None  # BT-130 (UN/ECE rec 20, e.g. C62, HUR)
    net_price: Decimal | None = None  # BT-146
    base_quantity: Decimal | None = None  # BT-149
    allowance_amount: Decimal = Decimal("0")  # BG-27 sum
    charge_amount: Decimal = Decimal("0")  # BG-28 sum
    net_amount: Decimal | None = None  # BT-131
    vat_category: str | None = None  # BT-151
    vat_rate: Decimal | None = None  # BT-152


class AllowanceCharge(BaseModel):
    """Document-level allowance (BG-20) or charge (BG-21)."""

    model_config = ConfigDict(extra="forbid")

    charge: bool = False
    amount: Decimal  # BT-92 / BT-99
    reason: str | None = None
    vat_category: str | None = None  # BT-95 / BT-102
    vat_rate: Decimal | None = None  # BT-96 / BT-103


class VatBreakdown(BaseModel):
    """BG-23."""

    model_config = ConfigDict(extra="forbid")

    category: str | None = None  # BT-118
    rate: Decimal | None = None  # BT-119
    basis_amount: Decimal | None = None  # BT-116
    tax_amount: Decimal | None = None  # BT-117
    exemption_reason: str | None = None  # BT-120


class Totals(BaseModel):
    """BG-22, BT-106..BT-115."""

    model_config = ConfigDict(extra="forbid")

    line_total: Decimal | None = None  # BT-106
    allowance_total: Decimal | None = None  # BT-107
    charge_total: Decimal | None = None  # BT-108
    tax_basis_total: Decimal | None = None  # BT-109
    tax_total: Decimal | None = None  # BT-110
    grand_total: Decimal | None = None  # BT-112
    prepaid: Decimal | None = None  # BT-113
    rounding: Decimal | None = None  # BT-114
    due_payable: Decimal | None = None  # BT-115


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    means_code: str | None = None  # BT-81 (58 = SEPA credit transfer)
    iban: str | None = None  # BT-84
    bic: str | None = None  # BT-86
    terms: str | None = None  # BT-20
    due_date: date | None = None  # BT-9


class Invoice(BaseModel):
    """One invoice in EN 16931 semantic terms."""

    model_config = ConfigDict(extra="forbid")

    guideline_id: str | None = None  # BT-24
    number: str | None = None  # BT-1
    issue_date: date | None = None  # BT-2
    type_code: str | None = "380"  # BT-3 (380 invoice, 381 credit note)
    currency: str | None = "EUR"  # BT-5
    buyer_reference: str | None = None  # BT-10
    order_reference: str | None = None  # BT-13
    note: str | None = None  # BT-22
    seller: Party = Field(default_factory=Party)
    buyer: Party = Field(default_factory=Party)
    lines: list[InvoiceLine] = Field(default_factory=list)
    allowances_charges: list[AllowanceCharge] = Field(default_factory=list)
    vat_breakdown: list[VatBreakdown] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)
    payment: Payment = Field(default_factory=Payment)
