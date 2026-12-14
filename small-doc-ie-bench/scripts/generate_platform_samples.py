# ruff: noqa: E501 -- document prose and PDF operators read better unwrapped
"""Generate the ADBI platform demo pack: synthetic French/English business documents.

Every person, company, address and identifier is fictional. Identifiers are
format-valid (Luhn, mod-97, NIR key) so detectors and validators fire on them,
but card numbers come from published test ranges, phones from the ARCEP
fiction ranges, emails from example domains and IPs from TEST-NET-3.

PDFs are written by a minimal built-in writer (base-14 Helvetica, WinAnsi,
uncompressed content streams), so output bytes depend only on the seed.

    python scripts/generate_platform_samples.py            # writes the pack
    python scripts/generate_platform_samples.py --check    # exit 1 if stale
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 723
OUT_DIR = ROOT / "samples" / "platform"
PUBLIC_DIR = ROOT / "frontend" / "public" / "samples"
TS_PATH = ROOT / "frontend" / "lib" / "samples.ts"

FOOTER_FR = "Document fictif - toutes les données sont synthétiques."
FOOTER_EN = "Fictitious document - all data is synthetic."

# ---------------------------------------------------------------- identifiers


def luhn_check_digit(payload: str) -> str:
    total = 0
    for index, char in enumerate(reversed(payload)):
        digit = int(char)
        if index % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10)


def _mod97(numeric: str) -> int:
    remainder = 0
    for char in numeric:
        remainder = (remainder * 10 + int(char)) % 97
    return remainder


def iban_check_digits(country: str, bban: str) -> str:
    rearranged = "".join(str(int(c, 36)) for c in bban + country + "00")
    return f"{98 - _mod97(rearranged):02d}"


def fake_iban_fr(rng: random.Random) -> str:
    """A FR76 IBAN with a valid RIB key and valid IBAN check digits."""
    while True:
        bank = f"{rng.randint(10000, 99999)}"
        branch = f"{rng.randint(0, 99999):05d}"
        account = f"{rng.randint(0, 10**11 - 1):011d}"
        rib_key = 97 - (89 * int(bank) + 15 * int(branch) + 3 * int(account)) % 97
        bban = f"{bank}{branch}{account}{rib_key:02d}"
        if iban_check_digits("FR", bban) == "76":
            compact = "FR76" + bban
            return " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))


def fake_siret(rng: random.Random) -> str:
    """A 14-digit SIRET (SIREN + NIC) whose SIREN and SIRET both pass Luhn."""
    siren = "".join(str(rng.randint(0, 9)) for _ in range(8))
    siren += luhn_check_digit(siren)
    nic = "".join(str(rng.randint(0, 9)) for _ in range(4))
    nic += luhn_check_digit(siren + nic)
    return f"{siren[:3]} {siren[3:6]} {siren[6:]} {nic}"


def vat_number(siret: str) -> str:
    siren = siret.replace(" ", "")[:9]
    return f"FR{(12 + 3 * (int(siren) % 97)) % 97:02d}{siren}"


def fake_nir(rng: random.Random, sex: int, birth: date, dept: str) -> str:
    """A 15-digit French social security number with a valid key."""
    body = f"{sex}{birth.year % 100:02d}{birth.month:02d}{dept}{rng.randint(1, 999):03d}{rng.randint(1, 999):03d}"
    return body + f"{97 - int(body) % 97:02d}"


# Published processor test numbers (never issued to real cardholders).
TEST_CARDS = ("4111111111111111", "4242424242424242", "5555555555554444", "5105105105105100")


def fake_card(rng: random.Random) -> str:
    number = rng.choice(TEST_CARDS)
    return " ".join(number[i : i + 4] for i in range(0, 16, 4))


def fake_phone_fr(rng: random.Random, mobile: bool) -> str:
    prefix = "06 39 98" if mobile else "01 99 00"
    return f"{prefix} {rng.randint(0, 99):02d} {rng.randint(0, 99):02d}"


def international(phone: str) -> str:
    return "+33 " + phone[1:]


FIRST_F = [
    "Camille",
    "Léa",
    "Manon",
    "Chloé",
    "Inès",
    "Sarah",
    "Juliette",
    "Élise",
    "Margaux",
    "Anaïs",
]
FIRST_M = [
    "Thomas",
    "Lucas",
    "Hugo",
    "Julien",
    "Antoine",
    "Mathis",
    "Bastien",
    "Rémi",
    "Nicolas",
    "Théo",
]
LAST = [
    "Durand",
    "Lefebvre",
    "Moreau",
    "Girard",
    "Fontaine",
    "Chevalier",
    "Robin",
    "Gauthier",
    "Perrin",
    "Morel",
    "Fournier",
    "Lambert",
    "Bonnet",
    "Mercier",
    "Rousseau",
    "Blanchard",
]
STREETS = [
    "rue des Tilleuls",
    "avenue des Acacias",
    "boulevard du Parc",
    "rue de la Fontaine",
    "allée des Peupliers",
    "chemin des Vignes",
    "rue du Moulin",
    "place des Marronniers",
]
CITIES = [
    ("69003", "Lyon", "69"),
    ("33000", "Bordeaux", "33"),
    ("44000", "Nantes", "44"),
    ("31000", "Toulouse", "31"),
    ("75011", "Paris", "75"),
    ("59000", "Lille", "59"),
]
COMPANY_STEMS = ["Atelier", "Groupe", "Société", "Maison", "Bureau", "Ateliers"]
COMPANY_NAMES = [
    "Brunet",
    "Vasseur",
    "Delorme",
    "Marchand",
    "Lemaire",
    "Carpentier",
    "Renaud",
    "Tessier",
]
COMPANY_FORMS = ["SARL", "SAS", "SA"]


@dataclass
class Person:
    first: str
    last: str
    sex: int
    birth: date
    street: str
    postcode: str
    city: str
    dept: str
    phone: str
    mobile: str
    email: str

    @property
    def name(self) -> str:
        return f"{self.first} {self.last}"

    @property
    def address(self) -> str:
        return f"{self.street}, {self.postcode} {self.city}"


@dataclass
class Company:
    name: str
    street: str
    postcode: str
    city: str
    siret: str
    phone: str
    email: str
    iban: str
    bic: str

    @property
    def address(self) -> str:
        return f"{self.street}, {self.postcode} {self.city}"

    @property
    def vat(self) -> str:
        return vat_number(self.siret)


def _ascii(text: str) -> str:
    table = str.maketrans("éèêëàâäîïôöùûüçÉÈ", "eeeeaaaiioouuucEE")
    return text.translate(table).lower()


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


class Faker:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self._used: set[str] = set()

    def person(self) -> Person:
        rng = self.rng
        while True:
            sex = rng.choice((1, 2))
            first = rng.choice(FIRST_M if sex == 1 else FIRST_F)
            last = rng.choice(LAST)
            if f"{first} {last}" not in self._used and last not in self._used:
                break
        self._used.update({f"{first} {last}", last})
        postcode, city, dept = rng.choice(CITIES)
        birth = date(rng.randint(1968, 2001), rng.randint(1, 12), rng.randint(1, 28))
        street = f"{rng.randint(2, 98)} {rng.choice(STREETS)}"
        domain = rng.choice(("example.fr", "example.com"))
        return Person(
            first,
            last,
            sex,
            birth,
            street,
            postcode,
            city,
            dept,
            phone=fake_phone_fr(rng, mobile=False),
            mobile=fake_phone_fr(rng, mobile=True),
            email=f"{_ascii(first)}.{_ascii(last)}@{domain}",
        )

    def company(self) -> Company:
        rng = self.rng
        while True:
            stem = rng.choice(COMPANY_NAMES)
            if stem not in self._used:
                break
        self._used.add(stem)
        name = f"{rng.choice(COMPANY_STEMS)} {stem} {rng.choice(COMPANY_FORMS)}"
        postcode, city, _ = rng.choice(CITIES)
        bic = f"{stem[:4].upper()}FRPP{rng.choice(('XXX', '100', '200'))}"
        return Company(
            name,
            f"{rng.randint(2, 120)} {rng.choice(STREETS)}",
            postcode,
            city,
            siret=fake_siret(rng),
            phone=fake_phone_fr(rng, mobile=False),
            email=f"contact.{_ascii(stem)}@example.fr",
            iban=fake_iban_fr(rng),
            bic=bic,
        )


# ------------------------------------------------------------------- money


def cents(value: Decimal) -> int:
    return int((value * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def vat_of(base_cents: int, rate: Decimal) -> int:
    return int((Decimal(base_cents) * rate / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def money(value: int, lang: str) -> str:
    euros = f"{value / 100:,.2f}"
    if lang == "fr":
        return euros.replace(",", " ").replace(".", ",") + " €"
    return "€" + euros


def amount(value: int) -> float:
    return round(value / 100, 2)


def rate_label(rate: Decimal, lang: str) -> str:
    text = f"{rate.normalize():f}"
    return (text.replace(".", ",") if lang == "fr" else text) + " %"


MONTHS_EN = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def fdate(day: date, lang: str) -> str:
    if lang == "fr":
        return f"{day.day:02d}/{day.month:02d}/{day.year}"
    return f"{day.day:02d} {MONTHS_EN[day.month - 1]} {day.year}"


# ------------------------------------------------------------------ layout

# Helvetica advance widths (AFM, 1/1000 em) for ASCII 32..126.
_WIDTHS = [
    278,
    278,
    355,
    556,
    556,
    889,
    667,
    191,
    333,
    333,
    389,
    584,
    278,
    333,
    278,
    278,
    556,
    556,
    556,
    556,
    556,
    556,
    556,
    556,
    556,
    556,
    278,
    278,
    584,
    584,
    584,
    556,
    1015,
    667,
    667,
    722,
    722,
    667,
    611,
    778,
    722,
    278,
    500,
    667,
    556,
    833,
    722,
    778,
    667,
    778,
    722,
    667,
    611,
    722,
    667,
    944,
    667,
    667,
    611,
    278,
    278,
    278,
    469,
    556,
    333,
    556,
    556,
    500,
    556,
    556,
    278,
    556,
    556,
    222,
    222,
    500,
    222,
    833,
    556,
    556,
    556,
    556,
    333,
    500,
    278,
    556,
    500,
    722,
    500,
    500,
    500,
    334,
    260,
    334,
    584,
]
_ACCENT_BASE = str.maketrans("éèêëàâäîïôöùûüçÉÈÀ’«»°", "eeeeaaaiioouuucEEA'<>o")


def text_width(text: str, size: float, bold: bool = False) -> float:
    total = 0
    for char in text.translate(_ACCENT_BASE):
        code = ord(char)
        total += _WIDTHS[code - 32] if 32 <= code <= 126 else 556
    return total * size / 1000 * (1.06 if bold else 1.0)


Color = tuple[float, float, float]
INK: Color = (0.1, 0.12, 0.16)
MUTED: Color = (0.42, 0.45, 0.5)
ACCENT: Color = (0.27, 0.3, 0.75)


@dataclass
class Page:
    width: float
    height: float
    ops: list[tuple[Any, ...]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(op[5] for op in self.ops if op[0] == "T")


class Canvas:
    """A cursor-based page builder; text order equals reading order."""

    def __init__(
        self, footer: str, width: float = 595, height: float = 842, margin: float = 50
    ) -> None:
        self.width, self.height, self.margin = width, height, margin
        self.footer = footer
        self.pages: list[Page] = []
        self.new_page()

    def new_page(self) -> None:
        self.page = Page(self.width, self.height)
        self.pages.append(self.page)
        self.y = self.height - self.margin

    def finish(self) -> list[Page]:
        for page in self.pages:
            page.ops.append(("T", self.margin, 24, 7, False, self.footer, MUTED))
        return self.pages

    def ensure(self, space: float) -> None:
        if self.y - space < self.margin + 20:
            self.new_page()

    def put(
        self,
        x: float,
        text: str,
        size: float = 10,
        bold: bool = False,
        align: str = "left",
        color: Color = INK,
    ) -> None:
        if align == "right":
            x -= text_width(text, size, bold)
        self.page.ops.append(("T", x, self.y, size, bold, text, color))

    def write(
        self,
        text: str,
        size: float = 10,
        bold: bool = False,
        x: float | None = None,
        color: Color = INK,
        gap: float = 1.45,
    ) -> None:
        self.ensure(size * gap)
        self.put(self.margin if x is None else x, text, size, bold, color=color)
        self.y -= size * gap

    def para(
        self,
        text: str,
        size: float = 10,
        bold: bool = False,
        gap: float = 1.4,
        keep: tuple[str, ...] = (),
    ) -> None:
        """Word-wrap ``text``; strings in ``keep`` (PII values) never break across lines."""
        limit = self.width - 2 * self.margin
        for value in keep:
            text = text.replace(value, value.replace(" ", "\x00"))
        words, current = [w.replace("\x00", " ") for w in text.split(" ")], ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and text_width(candidate, size, bold) > limit:
                self.write(current, size, bold, gap=gap)
                current = word
            else:
                current = candidate
        if current:
            self.write(current, size, bold, gap=gap)

    def space(self, amount: float) -> None:
        self.y -= amount

    def rule(self, color: Color = (0.82, 0.84, 0.87)) -> None:
        self.page.ops.append(("L", self.margin, self.y, self.width - self.margin, self.y, color))
        self.y -= 10

    def band(self, height: float, color: Color = (0.95, 0.96, 0.98)) -> None:
        self.page.ops.append(
            (
                "R",
                self.margin - 4,
                self.y - height + 12,
                self.width - 2 * self.margin + 8,
                height,
                color,
            )
        )

    def table(
        self, columns: Sequence[tuple[str, float, str]], rows: list[list[str]], size: float = 9
    ) -> None:
        """columns: (header, x, align) with x the left edge or right edge for 'right'."""
        self.ensure(size * 4)
        self.band(size * 1.9)
        for header, x, align in columns:
            self.put(x, header, size, True, align)
        self.y -= size * 2
        for row in rows:
            self.ensure(size * 2)
            for (_, x, align), cell in zip(columns, row, strict=True):
                self.put(x, cell, size, False, align)
            self.y -= size * 0.7
            self.rule()
            self.y += 10 - size * 1.1


# -------------------------------------------------------------- PDF writer


def _pdf_string(text: str) -> bytes:
    raw = text.encode("cp1252")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def _num(value: float) -> bytes:
    return f"{value:.2f}".rstrip("0").rstrip(".").encode()


def _content(page: Page) -> bytes:
    out: list[bytes] = []
    for op in page.ops:
        if op[0] == "R":
            _, x, y, w, h, (r, g, b) = op
            out.append(
                b"%s %s %s rg %s %s %s %s re f"
                % (_num(r), _num(g), _num(b), _num(x), _num(y), _num(w), _num(h))
            )
        elif op[0] == "L":
            _, x1, y1, x2, y2, (r, g, b) = op
            out.append(
                b"%s %s %s RG 0.6 w %s %s m %s %s l S"
                % (_num(r), _num(g), _num(b), _num(x1), _num(y1), _num(x2), _num(y2))
            )
        else:
            _, x, y, size, bold, text, (r, g, b) = op
            font = b"/F2" if bold else b"/F1"
            out.append(
                b"BT %s %s %s rg %s %s Tf 1 0 0 1 %s %s Tm %s Tj ET"
                % (_num(r), _num(g), _num(b), font, _num(size), _num(x), _num(y), _pdf_string(text))
            )
    return b"\n".join(out) + b"\n"


def render_pdf(pages: list[Page], title: str) -> bytes:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")
    pages_ref = add(b"")
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding /WinAnsiEncoding >>"
    f1, f2 = add(font % b"Helvetica"), add(font % b"Helvetica-Bold")
    kids = []
    for page in pages:
        stream = _content(page)
        content = add(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        kids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %s %s] /Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> /Contents %d 0 R >>"
                % (pages_ref, _num(page.width), _num(page.height), f1, f2, content)
            )
        )
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_ref
    objects[pages_ref - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % k for k in kids),
        len(kids),
    )
    info = add(b"<< /Title %s /Producer (ADBI synthetic sample generator) >>" % _pdf_string(title))

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    xref = buf.tell()
    buf.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        buf.write(b"%010d 00000 n \n" % offset)
    buf.write(
        b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, catalog, info, xref)
    )
    return buf.getvalue()


# --------------------------------------------------------------- documents


@dataclass
class Sample:
    id: str
    title: str
    kind: str  # pdf | image | text
    document_type: str
    language: str
    uses: list[str]
    pages: list[Page] = field(default_factory=list)
    text_body: str = ""
    image: bytes = b""
    image_lines: list[str] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)
    tables: list[dict[str, Any]] = field(default_factory=list)
    pii: list[tuple[str, str]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        if self.kind == "pdf":
            return "\f".join(page.text for page in self.pages)
        if self.kind == "image":
            return "\n".join(self.image_lines)
        return self.text_body

    @property
    def filename(self) -> str:
        return self.id + {"pdf": ".pdf", "image": ".png", "text": ".txt"}[self.kind]


def pii_spans(text: str, values: list[tuple[str, str]]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for pii_type, value in values:
        if (pii_type, value) in seen:
            continue
        seen.add((pii_type, value))
        start = text.find(value)
        if start < 0:
            raise ValueError(f"PII value {value!r} ({pii_type}) is not in the document text")
        while start >= 0:
            spans.append(
                {"type": pii_type, "value": value, "start": start, "end": start + len(value)}
            )
            start = text.find(value, start + len(value))
    return sorted(spans, key=lambda s: (s["start"], s["end"]))


def person_pii(
    p: Person, *, address: bool = True, phone: str | None = None, email: bool = True
) -> list[tuple[str, str]]:
    out = [("PERSON", p.name)]
    if address:
        out.append(("ADDRESS", p.address))
    if phone:
        out.append(("PHONE", phone))
    if email:
        out.append(("EMAIL", p.email))
    return out


def company_pii(c: Company, *, iban: bool = False) -> list[tuple[str, str]]:
    out = [("SIRET", c.siret), ("PHONE", c.phone), ("EMAIL", c.email)]
    if iban:
        out.append(("IBAN", c.iban))
    return out


FR_ITEMS = [
    ("Maintenance serveur (forfait mensuel)", Decimal("20"), (250, 900)),
    ("Licence logicielle annuelle", Decimal("20"), (300, 1500)),
    ("Formation sur site (journée)", Decimal("20"), (600, 1200)),
    ("Frais de déplacement", Decimal("20"), (40, 180)),
    ("Ouvrage technique « Réseaux »", Decimal("5.5"), (25, 60)),
    ("Plateau-repas équipe", Decimal("10"), (12, 25)),
]
EN_ITEMS = [
    ("Document capture setup", Decimal("20"), (400, 1200)),
    ("Monthly hosting (EU region)", Decimal("20"), (90, 300)),
    ("Support hours", Decimal("20"), (60, 110)),
    ("Training workbook", Decimal("5.5"), (20, 45)),
    ("On-site catering", Decimal("10"), (15, 30)),
]


def line_items(
    rng: random.Random, catalog: list[tuple[str, Decimal, tuple[int, int]]], count: int
) -> list[dict[str, Any]]:
    chosen = rng.sample(catalog[:-2], count - 1) + [rng.choice(catalog[-2:])]
    items: list[dict[str, Any]] = []
    for label, rate, (low, high) in chosen:
        qty = rng.randint(1, 6)
        unit = rng.randint(low * 100, high * 100) // 5 * 5
        items.append(
            {
                "description": label,
                "quantity": qty,
                "unit_price": unit,
                "vat_rate": rate,
                "total": qty * unit,
            }
        )
    return items


def totals(items: list[dict[str, Any]]) -> dict[str, Any]:
    subtotal = sum(i["total"] for i in items)
    by_rate: dict[Decimal, int] = {}
    for item in items:
        by_rate[item["vat_rate"]] = by_rate.get(item["vat_rate"], 0) + item["total"]
    vat: list[dict[str, Any]] = [
        {"rate": r, "base": b, "amount": vat_of(b, r)}
        for r, b in sorted(by_rate.items(), reverse=True)
    ]
    vat_total = sum(v["amount"] for v in vat)
    return {"subtotal": subtotal, "vat": vat, "vat_total": vat_total, "total": subtotal + vat_total}


def items_gt(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "description": i["description"],
            "quantity": i["quantity"],
            "unit_price": amount(i["unit_price"]),
            "vat_rate": float(i["vat_rate"]),
            "total": amount(i["total"]),
        }
        for i in items
    ]


def totals_gt(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "subtotal": amount(t["subtotal"]),
        "vat_breakdown": [
            {"rate": float(v["rate"]), "base": amount(v["base"]), "amount": amount(v["amount"])}
            for v in t["vat"]
        ],
        "vat_total": amount(t["vat_total"]),
        "total": amount(t["total"]),
    }


def _header(c: Canvas, company: Company, lang: str) -> None:
    c.write(company.name, 15, True, color=ACCENT, gap=1.5)
    c.write(company.address, 9, color=MUTED)
    c.write(
        f"SIRET : {company.siret}" if lang == "fr" else f"SIRET: {company.siret}", 9, color=MUTED
    )
    c.write(f"{'TVA intracom.' if lang == 'fr' else 'VAT no.'} {company.vat}", 9, color=MUTED)
    c.write(
        f"{'Tél.' if lang == 'fr' else 'Phone'} {company.phone} - {company.email}", 9, color=MUTED
    )
    c.space(12)


def _totals_block(c: Canvas, t: dict[str, Any], lang: str, right: float) -> None:
    label_x = right - 190
    c.space(6)
    rows = [
        ("Total HT" if lang == "fr" else "Subtotal (excl. VAT)", money(t["subtotal"], lang), False)
    ]
    for v in t["vat"]:
        label = (
            f"TVA {rate_label(v['rate'], lang)}"
            if lang == "fr"
            else f"VAT {rate_label(v['rate'], lang)}"
        )
        rows.append(
            (
                f"{label} ({'base' if lang == 'fr' else 'on'} {money(v['base'], lang)})",
                money(v["amount"], lang),
                False,
            )
        )
    rows.append(
        ("Total TTC" if lang == "fr" else "Total due (incl. VAT)", money(t["total"], lang), True)
    )
    for label, value, bold in rows:
        c.put(label_x - 60, label, 9.5, bold)
        c.put(right, value, 9.5, bold, align="right")
        c.space(14)


def invoice_classic(
    rng: random.Random, fk: Faker, seller: Company, buyer: Company, contact: Person, issued: date
) -> Sample:
    lang, right = "fr", 545
    number = f"FA-{issued.year}-{rng.randint(100, 999):04d}"
    due = issued + timedelta(days=30)
    items = line_items(rng, FR_ITEMS, 4)
    t = totals(items)
    c = Canvas(FOOTER_FR)
    _header(c, seller, lang)
    c.write(f"FACTURE N° {number}", 14, True)
    c.write(f"Date de facture : {fdate(issued, lang)}", 10)
    c.write(f"Échéance : {fdate(due, lang)}", 10)
    c.space(8)
    c.write("Facturé à", 9, True, color=MUTED)
    c.write(buyer.name, 10, True)
    c.write(f"À l'attention de {contact.name}", 10)
    c.write(buyer.address, 10)
    c.write(f"SIRET : {buyer.siret}", 10)
    c.space(14)
    columns = [
        ("Désignation", 50, "left"),
        ("Qté", 330, "right"),
        ("PU HT", 405, "right"),
        ("TVA", 455, "right"),
        ("Total HT", right, "right"),
    ]
    rows = [
        [
            i["description"],
            str(i["quantity"]),
            money(i["unit_price"], lang),
            rate_label(i["vat_rate"], lang),
            money(i["total"], lang),
        ]
        for i in items
    ]
    c.table(columns, rows)
    _totals_block(c, t, lang, right)
    c.space(14)
    c.write("Règlement par virement sous 30 jours.", 9.5)
    c.write(f"IBAN : {seller.iban}", 9.5)
    c.write(f"BIC : {seller.bic}", 9.5)
    c.write(
        "Pénalités de retard : 3 fois le taux d'intérêt légal. Indemnité forfaitaire de recouvrement : 40 €.",
        8,
        color=MUTED,
    )
    return Sample(
        "invoice-fr-classic",
        "Facture fournisseur (mise en page classique)",
        "pdf",
        "invoice",
        lang,
        ["parse", "extract", "tables", "pii", "redact", "classify", "search"],
        pages=c.finish(),
        fields={
            "invoice_number": number,
            "issue_date": issued.isoformat(),
            "due_date": due.isoformat(),
            "currency": "EUR",
            "seller": {
                "name": seller.name,
                "address": seller.address,
                "siret": seller.siret,
                "vat_number": seller.vat,
                "iban": seller.iban,
                "bic": seller.bic,
            },
            "buyer": {
                "name": buyer.name,
                "address": buyer.address,
                "siret": buyer.siret,
                "contact": contact.name,
            },
            "line_items": items_gt(items),
            **totals_gt(t),
        },
        tables=[{"columns": [col[0] for col in columns], "rows": rows}],
        pii=[("PERSON", contact.name), *company_pii(seller, iban=True), ("SIRET", buyer.siret)],
    )


def invoice_modern(
    rng: random.Random, fk: Faker, seller: Company, client: Person, issued: date
) -> Sample:
    lang, right = "en", 545
    number = f"INV-{issued.strftime('%y%m')}-{rng.randint(10, 99)}"
    due = issued + timedelta(days=15)
    items = line_items(rng, EN_ITEMS, 3)
    t = totals(items)
    c = Canvas(FOOTER_EN)
    c.band(46, (0.93, 0.94, 0.99))
    c.put(c.margin, "INVOICE", 22, True, color=ACCENT)
    c.put(right, number, 12, True, align="right")
    c.space(46)
    c.put(c.margin, "From", 9, True, color=MUTED)
    c.put(320, "Bill to", 9, True, color=MUTED)
    c.space(14)
    for left, rightcol in [
        (seller.name, client.name),
        (seller.address, client.address),
        (f"SIRET: {seller.siret}", international(client.mobile)),
        (seller.email, client.email),
    ]:
        c.put(c.margin, left, 9.5)
        c.put(320, rightcol, 9.5)
        c.space(13)
    c.space(10)
    c.write(f"Issued: {fdate(issued, lang)}    Due: {fdate(due, lang)}", 10)
    c.space(10)
    columns = [
        ("Item", 50, "left"),
        ("Qty", 330, "right"),
        ("Unit price", 410, "right"),
        ("VAT", 460, "right"),
        ("Amount", right, "right"),
    ]
    rows = [
        [
            i["description"],
            str(i["quantity"]),
            money(i["unit_price"], lang),
            rate_label(i["vat_rate"], lang),
            money(i["total"], lang),
        ]
        for i in items
    ]
    c.table(columns, rows)
    _totals_block(c, t, lang, right)
    c.space(12)
    c.write("Payment by bank transfer", 9.5, True)
    c.write(f"IBAN {seller.iban}  -  BIC {seller.bic}", 9.5)
    c.write(f"Reference: {number}", 9.5)
    return Sample(
        "invoice-en-modern",
        "Supplier invoice (modern layout, English)",
        "pdf",
        "invoice",
        lang,
        ["parse", "extract", "tables", "pii", "anonymize", "classify", "search"],
        pages=c.finish(),
        fields={
            "invoice_number": number,
            "issue_date": issued.isoformat(),
            "due_date": due.isoformat(),
            "currency": "EUR",
            "seller": {
                "name": seller.name,
                "address": seller.address,
                "siret": seller.siret,
                "iban": seller.iban,
                "bic": seller.bic,
            },
            "buyer": {
                "name": client.name,
                "address": client.address,
                "email": client.email,
                "phone": international(client.mobile),
            },
            "line_items": items_gt(items),
            **totals_gt(t),
        },
        tables=[{"columns": [col[0] for col in columns], "rows": rows}],
        pii=[
            *person_pii(client, phone=international(client.mobile)),
            ("SIRET", seller.siret),
            ("EMAIL", seller.email),
            ("IBAN", seller.iban),
        ],
    )


def purchase_order(
    rng: random.Random, buyer: Company, seller: Company, requester: Person, issued: date
) -> Sample:
    lang, right = "fr", 545
    number = f"BC-{issued.year}-{rng.randint(1000, 9999)}"
    delivery = issued + timedelta(days=10)
    items = line_items(rng, FR_ITEMS, 3)
    t = totals(items)
    c = Canvas(FOOTER_FR)
    _header(c, buyer, lang)
    c.write(f"BON DE COMMANDE N° {number}", 14, True)
    c.write(f"Date : {fdate(issued, lang)}", 10)
    c.write(f"Livraison souhaitée : {fdate(delivery, lang)}", 10)
    c.space(8)
    c.write("Fournisseur", 9, True, color=MUTED)
    c.write(seller.name, 10, True)
    c.write(seller.address, 10)
    c.space(6)
    c.write(f"Demandeur : {requester.name} - {requester.phone} - {requester.email}", 10)
    c.write(f"Adresse de livraison : {buyer.address}", 10)
    c.space(14)
    columns = [
        ("Article", 50, "left"),
        ("Qté", 330, "right"),
        ("PU HT", 420, "right"),
        ("Total HT", right, "right"),
    ]
    rows = [
        [
            i["description"],
            str(i["quantity"]),
            money(i["unit_price"], lang),
            money(i["total"], lang),
        ]
        for i in items
    ]
    c.table(columns, rows)
    _totals_block(c, t, lang, right)
    c.space(20)
    c.write("Bon pour accord - signature et cachet", 9.5, color=MUTED)
    return Sample(
        "purchase-order-fr",
        "Bon de commande",
        "pdf",
        "purchase_order",
        lang,
        ["parse", "extract", "tables", "classify"],
        pages=c.finish(),
        fields={
            "po_number": number,
            "issue_date": issued.isoformat(),
            "requested_delivery": delivery.isoformat(),
            "buyer": {"name": buyer.name, "siret": buyer.siret, "requester": requester.name},
            "supplier": {"name": seller.name},
            "line_items": items_gt(items),
            **totals_gt(t),
        },
        tables=[{"columns": [col[0] for col in columns], "rows": rows}],
        pii=[
            *company_pii(buyer),
            ("PERSON", requester.name),
            ("PHONE", requester.phone),
            ("EMAIL", requester.email),
        ],
        extra={"_items": items},
    )


def delivery_note(
    rng: random.Random, seller: Company, buyer: Company, po: Sample, receiver: Person, shipped: date
) -> Sample:
    lang = "fr"
    number = f"BL-{shipped.year}-{rng.randint(1000, 9999)}"
    carrier = rng.choice(("Transports Exemple", "Express Fictif", "Logistique Démo"))
    lines = []
    for item in po.extra["_items"]:
        delivered = item["quantity"] if rng.random() > 0.3 else max(1, item["quantity"] - 1)
        lines.append(
            {
                "description": item["description"],
                "ordered": item["quantity"],
                "delivered": delivered,
                "backorder": item["quantity"] - delivered,
            }
        )
    c = Canvas(FOOTER_FR)
    _header(c, seller, lang)
    c.write(f"BON DE LIVRAISON N° {number}", 14, True)
    c.write(f"Date d'expédition : {fdate(shipped, lang)}", 10)
    c.write(f"Référence commande : {po.fields['po_number']}", 10)
    c.write(f"Transporteur : {carrier}", 10)
    c.space(8)
    c.write("Livré à", 9, True, color=MUTED)
    c.write(buyer.name, 10, True)
    c.write(buyer.address, 10)
    c.space(14)
    columns = [
        ("Article", 50, "left"),
        ("Commandé", 380, "right"),
        ("Livré", 450, "right"),
        ("Reliquat", 545, "right"),
    ]
    rows = [
        [ln["description"], str(ln["ordered"]), str(ln["delivered"]), str(ln["backorder"])]
        for ln in lines
    ]
    c.table(columns, rows)
    c.space(24)
    c.write(f"Réceptionné par : {receiver.name}", 10)
    c.write("Signature : ____________________", 10)
    return Sample(
        "delivery-note-fr",
        "Bon de livraison",
        "pdf",
        "delivery_note",
        lang,
        ["parse", "extract", "tables", "classify"],
        pages=c.finish(),
        fields={
            "delivery_note_number": number,
            "ship_date": shipped.isoformat(),
            "po_number": po.fields["po_number"],
            "carrier": carrier,
            "receiver": receiver.name,
            "lines": lines,
        },
        tables=[{"columns": [col[0] for col in columns], "rows": rows}],
        pii=[*company_pii(seller), ("PERSON", receiver.name)],
    )


def receipt(rng: random.Random, card: str, day: date) -> Sample:
    lang = "fr"
    catalog = [
        ("Café allongé", Decimal("10"), 250),
        ("Croissant", Decimal("5.5"), 140),
        ("Jus d'orange pressé", Decimal("10"), 450),
        ("Sandwich jambon-beurre", Decimal("10"), 590),
        ("Eau minérale 50 cl", Decimal("5.5"), 220),
        ("Tarte aux pommes", Decimal("5.5"), 380),
    ]
    items: list[dict[str, Any]] = []
    for label, rate, unit in rng.sample(catalog, 4):
        qty = rng.randint(1, 3)
        items.append(
            {
                "description": label,
                "quantity": qty,
                "unit_price": unit,
                "vat_rate": rate,
                "total": qty * unit,
            }
        )
    # Retail prices are VAT-inclusive: the printed total is the sum of lines, VAT is extracted from it.
    ttc = sum(i["total"] for i in items)
    vat: list[dict[str, Any]] = []
    for rate in sorted({i["vat_rate"] for i in items}, reverse=True):
        gross = sum(i["total"] for i in items if i["vat_rate"] == rate)
        net = int(
            (Decimal(gross) * 100 / (100 + rate)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        )
        vat.append({"rate": rate, "base": net, "amount": gross - net})
    c = Canvas(FOOTER_FR, width=226, height=480, margin=16)
    c.write("BOULANGERIE DÉMO", 12, True)
    c.write("8 place des Marronniers, 44000 Nantes", 7.5, color=MUTED)
    c.write(f"Le {fdate(day, lang)} à 08:4{rng.randint(0, 9)}", 7.5)
    c.write(f"Ticket n° {rng.randint(10000, 99999)}", 7.5)
    c.rule()
    for item in items:
        c.put(16, f"{item['quantity']} x {item['description']}", 8)
        c.put(210, money(item["total"], lang), 8, align="right")
        c.space(12)
    c.rule()
    c.put(16, "TOTAL TTC", 10, True)
    c.put(210, money(ttc, lang), 10, True, align="right")
    c.space(16)
    for v in vat:
        c.put(16, f"dont TVA {rate_label(v['rate'], lang)}", 7.5)
        c.put(210, money(v["amount"], lang), 7.5, align="right")
        c.space(10)
    c.space(6)
    c.write(f"Payé par carte {card}", 7.5)
    c.write("Merci de votre visite !", 7.5)
    return Sample(
        "receipt-fr",
        "Ticket de caisse",
        "pdf",
        "receipt",
        lang,
        ["parse", "extract", "pii", "redact", "classify"],
        pages=c.finish(),
        fields={
            "date": day.isoformat(),
            "merchant": "Boulangerie Démo",
            "currency": "EUR",
            "line_items": items_gt(items),
            "total": amount(ttc),
            "vat_breakdown": [
                {"rate": float(v["rate"]), "base": amount(v["base"]), "amount": amount(v["amount"])}
                for v in vat
            ],
            "payment_card": card,
        },
        pii=[("CREDIT_CARD", card)],
    )


@dataclass
class ContractTerms:
    reference: str
    start: date
    months: int
    monthly_fee: int
    notice_months: int
    city: str
    liability_cap: int | None = None
    payment_days: int = 30


def _contract_doc(
    sample_id: str,
    title: str,
    provider: Company,
    client: Company,
    provider_rep: Person,
    client_rep: Person,
    terms: ContractTerms,
    uses: list[str],
) -> Sample:
    lang = "fr"
    end = terms.start.replace(year=terms.start.year + terms.months // 12) - timedelta(days=1)
    c = Canvas(FOOTER_FR)
    c.write("CONTRAT DE PRESTATION DE SERVICES", 15, True, color=ACCENT)
    c.write(f"Référence : {terms.reference}", 9.5, color=MUTED)
    c.space(8)
    c.write("ENTRE LES SOUSSIGNÉS", 10, True)
    c.para(
        f"{provider.name}, dont le siège est situé {provider.address}, immatriculée sous le SIRET {provider.siret}, "
        f"représentée par {provider_rep.name}, ci-après « le Prestataire » ;",
        keep=(provider.address, provider.siret, provider_rep.name),
    )
    c.para(
        f"ET {client.name}, dont le siège est situé {client.address}, immatriculée sous le SIRET {client.siret}, "
        f"représentée par {client_rep.name}, ci-après « le Client ».",
        keep=(client.address, client.siret, client_rep.name),
    )
    c.space(6)
    clauses = [
        (
            "Article 1 - Objet",
            "Le Prestataire assure pour le Client l'hébergement, la maintenance et le support "
            "de sa plateforme de traitement documentaire.",
        ),
        (
            "Article 2 - Durée",
            f"Le présent contrat prend effet le {fdate(terms.start, lang)} pour une durée de "
            f"{terms.months} mois, soit jusqu'au {fdate(end, lang)}. Il est renouvelable par avenant.",
        ),
        (
            "Article 3 - Prix",
            f"En contrepartie, le Client verse une redevance mensuelle de {money(terms.monthly_fee, lang)} HT, "
            f"payable à {terms.payment_days} jours date de facture.",
        ),
    ]
    if terms.liability_cap is not None:
        clauses.append(
            (
                "Article 4 - Responsabilité",
                "La responsabilité totale du Prestataire est plafonnée à "
                f"{money(terms.liability_cap, lang)} sur la durée du contrat.",
            )
        )
    clauses += [
        (
            f"Article {len(clauses) + 1} - Résiliation",
            f"Chaque partie peut résilier le contrat par lettre recommandée avec accusé de réception, moyennant un "
            f"préavis de {terms.notice_months} mois. En cas de manquement grave non réparé dans un délai de 30 jours "
            f"après mise en demeure, la résiliation est immédiate.",
        ),
        (
            f"Article {len(clauses) + 2} - Données personnelles",
            "Les parties s'engagent à respecter le Règlement (UE) 2016/679. Les données traitées restent hébergées dans l'Union européenne.",
        ),
        (
            f"Article {len(clauses) + 3} - Droit applicable",
            "Le contrat est soumis au droit français. Tout litige relève du tribunal de commerce compétent.",
        ),
    ]
    for heading, body in clauses:
        c.ensure(60)
        c.space(4)
        c.write(heading, 10.5, True)
        c.para(body)
    c.ensure(90)
    c.space(14)
    c.write(
        f"Fait à {terms.city}, le {fdate(terms.start - timedelta(days=7), lang)}, en deux exemplaires.",
        10,
    )
    c.space(10)
    c.put(c.margin, "Pour le Prestataire", 9.5, True)
    c.put(320, "Pour le Client", 9.5, True)
    c.space(14)
    c.put(c.margin, provider_rep.name, 9.5)
    c.put(320, client_rep.name, 9.5)
    c.space(14)
    return Sample(
        sample_id,
        title,
        "pdf",
        "contract",
        lang,
        uses,
        pages=c.finish(),
        fields={
            "reference": terms.reference,
            "parties": [
                {
                    "role": "provider",
                    "name": provider.name,
                    "siret": provider.siret,
                    "representative": provider_rep.name,
                },
                {
                    "role": "client",
                    "name": client.name,
                    "siret": client.siret,
                    "representative": client_rep.name,
                },
            ],
            "effective_date": terms.start.isoformat(),
            "end_date": end.isoformat(),
            "duration_months": terms.months,
            "monthly_fee_excl_vat": amount(terms.monthly_fee),
            "payment_terms_days": terms.payment_days,
            "notice_period_months": terms.notice_months,
            "liability_cap": amount(terms.liability_cap)
            if terms.liability_cap is not None
            else None,
            "governing_law": "France",
        },
        pii=[
            ("PERSON", provider_rep.name),
            ("PERSON", client_rep.name),
            ("SIRET", provider.siret),
            ("SIRET", client.siret),
        ],
    )


def contract_pair(
    fk: Faker, rng: random.Random, base_terms: ContractTerms
) -> tuple[Sample, Sample]:
    provider, client = fk.company(), fk.company()
    prep, crep = fk.person(), fk.person()
    v1 = _contract_doc(
        "contract-v1",
        "Contrat de prestation - version 1",
        provider,
        client,
        prep,
        crep,
        base_terms,
        ["compare"],
    )
    v2_terms = ContractTerms(
        base_terms.reference.replace("-A", "-B"),
        base_terms.start,
        base_terms.months + 12,
        base_terms.monthly_fee + rng.choice((15000, 25000, 40000)),
        base_terms.notice_months + 1,
        base_terms.city,
        liability_cap=base_terms.monthly_fee * 12,
        payment_days=45,
    )
    v2 = _contract_doc(
        "contract-v2",
        "Contrat de prestation - version 2 (avenant)",
        provider,
        client,
        prep,
        crep,
        v2_terms,
        ["compare"],
    )
    changes = []
    for key in (
        "reference",
        "end_date",
        "duration_months",
        "monthly_fee_excl_vat",
        "payment_terms_days",
        "notice_period_months",
        "liability_cap",
    ):
        if v1.fields[key] != v2.fields[key]:
            changes.append({"field": key, "before": v1.fields[key], "after": v2.fields[key]})
    v2.extra["compare"] = {
        "against": "contract-v1",
        "changes": changes,
        "added_clauses": ["Article 4 - Responsabilité"],
        "removed_clauses": [],
    }
    v1.extra["compare"] = {"against": "contract-v2"}
    return v1, v2


def cv(rng: random.Random, p: Person) -> Sample:
    lang = "fr"
    c = Canvas(FOOTER_FR)
    c.write(p.name, 20, True, color=ACCENT, gap=1.4)
    c.write("Cheffe de projet data" if p.sex == 2 else "Chef de projet data", 12, color=MUTED)
    c.space(4)
    c.write(p.address, 9.5)
    c.write(f"{p.mobile} - {p.email}", 9.5)
    c.write(f"Né{'e' if p.sex == 2 else ''} le {fdate(p.birth, lang)}", 9.5)
    c.write(f"linkedin.example.com/in/{_ascii(p.first)}-{_ascii(p.last)}", 9.5)
    c.space(10)
    sections = [
        (
            "EXPÉRIENCE",
            [
                (
                    "2022 - aujourd'hui",
                    "Responsable data, Groupe Fictif Industries (Lyon)",
                    "Pilotage d'une équipe de 6 personnes ; mise en place d'une chaîne d'extraction documentaire.",
                ),
                (
                    "2018 - 2022",
                    "Analyste BI, Société Démo Services (Nantes)",
                    "Tableaux de bord financiers, automatisation du rapprochement des factures fournisseurs.",
                ),
                (
                    "2016 - 2018",
                    "Consultant(e) junior, Cabinet Exemple Conseil (Paris)",
                    "Audit de processus achats pour des clients de la distribution.",
                ),
            ],
        ),
        (
            "FORMATION",
            [
                ("2016", "Master Ingénierie des données, Université Exemple", ""),
                ("2014", "Licence Mathématiques appliquées", ""),
            ],
        ),
    ]
    for heading, entries in sections:
        c.write(heading, 11, True)
        c.rule()
        for period, role, detail in entries:
            c.put(c.margin, period, 9.5, True)
            c.put(160, role, 9.5)
            c.space(13)
            if detail:
                c.put(160, detail, 8.5, color=MUTED)
                c.space(15)
        c.space(8)
    c.write("COMPÉTENCES", 11, True)
    c.rule()
    c.write(
        "Python, SQL, dbt, Power BI ; gestion de projet agile ; anglais courant (C1), espagnol (B2).",
        9.5,
    )
    return Sample(
        "cv-fr",
        "Curriculum vitae",
        "pdf",
        "cv",
        lang,
        ["parse", "extract", "pii", "anonymize", "redact", "search", "classify"],
        pages=c.finish(),
        fields={
            "name": p.name,
            "email": p.email,
            "phone": p.mobile,
            "address": p.address,
            "date_of_birth": p.birth.isoformat(),
            "current_title": "Cheffe de projet data" if p.sex == 2 else "Chef de projet data",
            "skills": ["Python", "SQL", "dbt", "Power BI"],
            "languages": ["anglais", "espagnol"],
        },
        pii=[*person_pii(p, phone=p.mobile), ("DATE_OF_BIRTH", fdate(p.birth, lang))],
    )


def bank_statement(
    rng: random.Random, p: Person, iban: str, card_last4: str, start: date
) -> Sample:
    lang = "fr"
    opening = rng.randint(80_000, 350_000)
    labels_debit = [
        "PRLV SEPA Énergie Exemple",
        "CB Supermarché Démo",
        "PRLV Assurance Fictive",
        "CB Station Exemple",
        "Loyer - virement permanent",
        "CB Librairie Démo",
    ]
    rows_data: list[dict[str, Any]] = [
        {
            "date": start + timedelta(days=2),
            "label": "VIR SALAIRE GROUPE FICTIF",
            "debit": 0,
            "credit": rng.randint(220_000, 340_000),
        }
    ]
    for offset, label in zip(
        sorted(rng.sample(range(3, 28), 5)), rng.sample(labels_debit, 5), strict=True
    ):
        lab = f"{label} X{card_last4}" if label.startswith("CB") else label
        rows_data.append(
            {
                "date": start + timedelta(days=offset),
                "label": lab,
                "debit": rng.randint(1_500, 95_000),
                "credit": 0,
            }
        )
    balance = opening
    for row in rows_data:
        balance += row["credit"] - row["debit"]
        row["balance"] = balance
    end = start + timedelta(days=29)
    c = Canvas(FOOTER_FR)
    c.write("BANQUE EXEMPLE", 15, True, color=ACCENT)
    c.write("Relevé de compte courant", 11)
    c.write(f"Période du {fdate(start, lang)} au {fdate(end, lang)}", 9.5, color=MUTED)
    c.space(8)
    c.write(p.name, 10, True)
    c.write(p.address, 10)
    c.space(6)
    c.write(f"IBAN : {iban}", 10)
    c.write("BIC : BEXAFRPPXXX", 10)
    c.space(10)
    c.put(c.margin, "Solde au début de période", 10, True)
    c.put(545, money(opening, lang), 10, True, align="right")
    c.space(18)
    columns = [
        ("Date", 50, "left"),
        ("Libellé", 110, "left"),
        ("Débit", 400, "right"),
        ("Crédit", 470, "right"),
        ("Solde", 545, "right"),
    ]
    rows = [
        [
            fdate(r["date"], lang),
            r["label"],
            money(r["debit"], lang) if r["debit"] else "",
            money(r["credit"], lang) if r["credit"] else "",
            money(r["balance"], lang),
        ]
        for r in rows_data
    ]
    c.table(columns, rows)
    c.space(4)
    c.put(c.margin, "Solde en fin de période", 10, True)
    c.put(545, money(balance, lang), 10, True, align="right")
    c.space(14)
    return Sample(
        "bank-statement-fr",
        "Relevé bancaire (1 page)",
        "pdf",
        "bank_statement",
        lang,
        ["parse", "extract", "tables", "pii", "redact", "classify"],
        pages=c.finish(),
        fields={
            "account_holder": p.name,
            "iban": iban,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "opening_balance": amount(opening),
            "closing_balance": amount(balance),
            "currency": "EUR",
            "transactions": [
                {
                    "date": r["date"].isoformat(),
                    "label": r["label"],
                    "debit": amount(r["debit"]),
                    "credit": amount(r["credit"]),
                    "balance": amount(r["balance"]),
                }
                for r in rows_data
            ],
        },
        tables=[{"columns": [col[0] for col in columns], "rows": rows}],
        pii=[("PERSON", p.name), ("ADDRESS", p.address), ("IBAN", iban)],
    )


def id_card(rng: random.Random, p: Person) -> Sample:
    from PIL import Image, ImageDraw, ImageFont

    # Pillow's bundled font has no accented glyphs; ID cards print unaccented capitals anyway.
    p = replace(
        p, first=_plain(p.first), last=_plain(p.last), street=_plain(p.street), city=_plain(p.city)
    )
    doc_number = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(9))
    expiry = date(2026 + rng.randint(3, 9), p.birth.month, p.birth.day)
    lines = [
        "REPUBLIQUE FICTIVE - CARTE D'IDENTITE",
        "SPECIMEN",
        f"Nom : {p.last.upper()}",
        f"Prenom(s) : {p.first}",
        f"Sexe : {'F' if p.sex == 2 else 'M'}",
        f"Ne(e) le : {fdate(p.birth, 'fr')}",
        f"a : {p.city}",
        f"No du document : {doc_number}",
        f"Expire le : {fdate(expiry, 'fr')}",
        f"Adresse : {p.address}",
    ]
    img = Image.new("RGB", (680, 430), (236, 241, 250))
    draw = ImageDraw.Draw(img)

    def font(size: int) -> Any:
        return ImageFont.load_default(size=size)

    draw.rectangle((0, 0, 679, 56), fill=(52, 64, 160))
    draw.text((20, 16), lines[0], fill=(255, 255, 255), font=font(22))
    draw.rounded_rectangle((24, 84, 194, 294), radius=8, fill=(205, 212, 228))
    draw.ellipse((79, 110, 139, 170), fill=(160, 170, 192))
    draw.pieslice((49, 180, 169, 300), 180, 360, fill=(160, 170, 192))
    y = 84
    for text in lines[2:]:
        draw.text((220, y), text, fill=(25, 30, 40), font=font(19))
        y += 31
    # Stamps sit over the photo and below the fields, never across a printed value.
    draw.text((200, 322), "SPECIMEN", fill=(200, 30, 30), font=font(64))
    stamp = Image.new("RGBA", (200, 44), (0, 0, 0, 0))
    ImageDraw.Draw(stamp).text((4, 4), "SPECIMEN", fill=(200, 30, 30, 170), font=font(34))
    stamp = stamp.rotate(30, expand=True)
    img.paste(stamp, (18, 130), stamp)
    notice = "Specimen fictif - aucune valeur legale. Donnees synthetiques."
    draw.text((20, 400), notice, fill=(90, 96, 110), font=font(14))
    lines.append(notice)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return Sample(
        "id-card-specimen",
        "Carte d'identité (SPECIMEN)",
        "image",
        "id_card",
        "fr",
        ["parse", "extract", "pii", "redact", "anonymize", "classify"],
        image=buf.getvalue(),
        image_lines=lines,
        fields={
            "last_name": p.last.upper(),
            "first_names": p.first,
            "sex": "F" if p.sex == 2 else "M",
            "date_of_birth": p.birth.isoformat(),
            "place_of_birth": p.city,
            "document_number": doc_number,
            "expiry_date": expiry.isoformat(),
            "address": p.address,
            "specimen": True,
        },
        pii=[
            ("PERSON", p.last.upper()),
            ("PERSON", p.first),
            ("DATE_OF_BIRTH", fdate(p.birth, "fr")),
            ("ID_DOCUMENT_NUMBER", doc_number),
            ("ADDRESS", p.address),
        ],
    )


def _email(
    sample_id: str,
    title: str,
    lang: str,
    sender: str,
    to: str,
    subject: str,
    sent: str,
    body: str,
    category: str,
    pii: list[tuple[str, str]],
    fields: dict[str, Any],
) -> Sample:
    text = f"From: {sender}\nTo: {to}\nDate: {sent}\nSubject: {subject}\n\n{body.strip()}\n"
    return Sample(
        sample_id,
        title,
        "text",
        "email",
        lang,
        ["pii", "anonymize", "redact", "classify"],
        text_body=text,
        fields={"category": category, "subject": subject, **fields},
        pii=[*pii, ("EMAIL", to)],
    )


def support_emails(rng: random.Random, fk: Faker, card: str) -> list[Sample]:
    a, b, cc = fk.person(), fk.person(), fk.person()
    order = f"CMD-{rng.randint(100000, 999999)}"
    nir = fake_nir(rng, b.sex, b.birth, b.dept)
    iban = fake_iban_fr(rng)
    ip = f"203.0.113.{rng.randint(2, 254)}"
    e1 = _email(
        "support-email-refund-fr",
        "E-mail support : demande de remboursement",
        "fr",
        f"{a.name} <{a.email}>",
        "service-client@example.fr",
        f"Remboursement commande {order}",
        "Mon, 02 Nov 2026 09:14:00 +0100",
        f"""
Bonjour,

J'ai été débité deux fois pour la commande {order}. La carte utilisée est la {card}.
Pouvez-vous rembourser le doublon ? Vous pouvez me joindre au {a.mobile} en journée.

Adresse de livraison : {a.address}

Merci d'avance,
{a.name}
""",
        "billing_refund",
        [
            ("EMAIL", a.email),
            ("CREDIT_CARD", card),
            ("PHONE", a.mobile),
            ("ADDRESS", a.address),
            ("PERSON", a.name),
        ],
        {"order_number": order, "customer": a.name},
    )
    e2 = _email(
        "support-email-payroll-fr",
        "E-mail RH : changement de coordonnées bancaires",
        "fr",
        f"{b.name} <{b.email}>",
        "paie@example.fr",
        "Mise à jour de mon RIB pour la paie",
        "Tue, 03 Nov 2026 17:42:00 +0100",
        f"""
Bonjour le service paie,

Suite à mon changement de banque, merci de verser mon salaire sur le compte suivant :
IBAN {iban}

Pour retrouver mon dossier : numéro de sécurité sociale {nir}, né{"e" if b.sex == 2 else ""} le {fdate(b.birth, "fr")}.
Mon téléphone : {b.phone}

Cordialement,
{b.name}
""",
        "hr_payroll",
        [
            ("EMAIL", b.email),
            ("IBAN", iban),
            ("NATIONAL_ID", nir),
            ("DATE_OF_BIRTH", fdate(b.birth, "fr")),
            ("PHONE", b.phone),
            ("PERSON", b.name),
        ],
        {"employee": b.name},
    )
    e3 = _email(
        "support-email-account-en",
        "Support e-mail: locked account (English)",
        "en",
        f"{cc.name} <{cc.email}>",
        "helpdesk@example.com",
        "Locked out of my account",
        "Wed, 04 Nov 2026 08:03:00 +0000",
        f"""
Hi team,

Since this morning I cannot log in; the portal says my account is locked after a login from {ip}, which was not me.
My username is {cc.email} and my date of birth is {cc.birth.isoformat()} if you need to verify.
Please call me back on {international(cc.mobile)}.

Thanks,
{cc.name}
""",
        "account_security",
        [
            ("EMAIL", cc.email),
            ("IP_ADDRESS", ip),
            ("DATE_OF_BIRTH", cc.birth.isoformat()),
            ("PHONE", international(cc.mobile)),
            ("PERSON", cc.name),
        ],
        {"customer": cc.name},
    )
    return [e1, e2, e3]


def bundle(parts: list[Sample]) -> Sample:
    pages: list[Page] = []
    segments = []
    pii: list[tuple[str, str]] = []
    for part in parts:
        first = len(pages) + 1
        pages.extend(part.pages)
        segments.append(
            {
                "source_id": part.id,
                "document_type": part.document_type,
                "page_start": first,
                "page_end": len(pages),
            }
        )
        pii.extend(part.pii)
    return Sample(
        "bundle-5-documents",
        "Liasse de 5 documents (facture, commande, livraison, contrat, ticket)",
        "pdf",
        "bundle",
        "fr",
        ["split", "classify", "parse"],
        pages=pages,
        fields={"document_count": len(parts)},
        pii=pii,
        extra={"segments": segments},
    )


# ---------------------------------------------------------------- assembly


def build_samples(seed: int = DEFAULT_SEED) -> list[Sample]:
    rng = random.Random(seed)  # noqa: S311 -- reproducible fake data, not security
    fk = Faker(rng)
    issued = date(2026, 11, 2) + timedelta(days=rng.randint(0, 20))
    seller, buyer, studio = fk.company(), fk.company(), fk.company()
    contact, client, requester, receiver = fk.person(), fk.person(), fk.person(), fk.person()
    card = fake_card(rng)

    inv_a = invoice_classic(rng, fk, seller, buyer, contact, issued)
    inv_b = invoice_modern(rng, fk, studio, client, issued + timedelta(days=3))
    po = purchase_order(rng, buyer, seller, requester, issued - timedelta(days=12))
    dn = delivery_note(rng, seller, buyer, po, receiver, issued - timedelta(days=4))
    ticket = receipt(rng, card, issued + timedelta(days=1))
    terms = ContractTerms(
        f"CT-{issued.year}-{rng.randint(100, 999)}-A",
        date(2027, 1, 1),
        12,
        rng.randint(80, 240) * 1000,
        3,
        seller.city,
    )
    contract = _contract_doc(
        "contract-fr",
        "Contrat de prestation de services",
        seller,
        buyer,
        fk.person(),
        contact,
        terms,
        ["parse", "extract", "pii", "classify", "search"],
    )
    v1, v2 = contract_pair(
        fk,
        rng,
        ContractTerms(
            f"CT-{issued.year}-{rng.randint(100, 999)}-A",
            date(2027, 3, 1),
            12,
            rng.randint(80, 240) * 1000,
            2,
            "Bordeaux",
        ),
    )
    holder = fk.person()
    statement = bank_statement(
        rng, holder, fake_iban_fr(rng), card.replace(" ", "")[-4:], date(2026, 10, 1)
    )
    card_person = fk.person()
    samples = [
        inv_a,
        inv_b,
        po,
        dn,
        ticket,
        contract,
        id_card(rng, card_person),
        cv(rng, fk.person()),
        statement,
        *support_emails(rng, fk, fake_card(rng)),
        bundle([inv_a, po, dn, contract, ticket]),
        v1,
        v2,
    ]
    for sample in samples:
        sample.extra.pop("_items", None)
    return samples


def ground_truth(sample: Sample, seed: int) -> dict[str, Any]:
    text = sample.text
    gt: dict[str, Any] = {
        "id": sample.id,
        "document_type": sample.document_type,
        "language": sample.language,
        "synthetic": True,
        "seed": seed,
        "file": sample.filename,
        "fields": sample.fields,
        "tables": sample.tables,
        "pii": pii_spans(text, sample.pii),
        "text": text,
    }
    if sample.kind == "pdf":
        gt["page_count"] = len(sample.pages)
    gt.update(sample.extra)
    return gt


def _dump(data: Any) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def manifest_entry(sample: Sample, size: int) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": sample.id,
        "title": sample.title,
        "kind": sample.kind,
        "document_type": sample.document_type,
        "language": sample.language,
        "uses": sample.uses,
        "path": sample.filename,
        "ground_truth": f"{sample.id}.gt.json",
        "mime": {"pdf": "application/pdf", "image": "image/png", "text": "text/plain"}[sample.kind],
    }
    if sample.kind != "image":  # PNG encoding varies across Pillow/zlib builds
        entry["bytes"] = size
    if sample.kind == "pdf":
        entry["pages"] = len(sample.pages)
    if "compare" in sample.extra:
        entry["pair"] = sample.extra["compare"]["against"]
    return entry


def build(seed: int = DEFAULT_SEED) -> dict[str, bytes]:
    """All generated files keyed by their path relative to the pack root."""
    files: dict[str, bytes] = {}
    entries = []
    for sample in build_samples(seed):
        if sample.kind == "pdf":
            payload = render_pdf(sample.pages, sample.title)
        elif sample.kind == "image":
            payload = sample.image
        else:
            payload = sample.text_body.encode("utf-8")
        files[sample.filename] = payload
        files[f"{sample.id}.gt.json"] = _dump(ground_truth(sample, seed))
        entries.append(manifest_entry(sample, len(payload)))
    files["manifest.json"] = _dump(
        {"version": 1, "seed": seed, "synthetic": True, "samples": entries}
    )
    return files


TS_HEADER = """// Generated by scripts/generate_platform_samples.py -- do not edit by hand.
// Synthetic demo documents (all data fictional) served from /samples.

export type SampleUse =
  | "parse"
  | "pii"
  | "anonymize"
  | "redact"
  | "classify"
  | "split"
  | "tables"
  | "compare"
  | "extract"
  | "search";

export interface Sample {
  id: string;
  title: string;
  kind: "pdf" | "image" | "text";
  document_type: string;
  language: "fr" | "en";
  uses: SampleUse[];
  /** File name under SAMPLES_BASE. */
  path: string;
  /** Ground-truth JSON file name under SAMPLES_BASE. */
  ground_truth: string;
  mime: string;
  /** Omitted for images, whose encoded size varies by Pillow build. */
  bytes?: number;
  pages?: number;
  /** The other half of a compare pair. */
  pair?: string;
}

export const SAMPLES_BASE = "/samples";

"""

TS_FOOTER = """
export function sampleUrl(sample: Sample): string {
  return `${SAMPLES_BASE}/${sample.path}`;
}

export function groundTruthUrl(sample: Sample): string {
  return `${SAMPLES_BASE}/${sample.ground_truth}`;
}

export function samplesFor(use: SampleUse): Sample[] {
  return SAMPLES.filter((sample) => sample.uses.includes(use));
}

export function getSample(id: string): Sample | undefined {
  return SAMPLES.find((sample) => sample.id === id);
}

/** Fetch a sample as a File, ready for an upload form or FormData. */
export async function fetchSampleFile(sample: Sample): Promise<File> {
  const response = await fetch(sampleUrl(sample));
  if (!response.ok) throw new Error(`Sample ${sample.id} unavailable (${response.status})`);
  const blob = await response.blob();
  return new File([blob], sample.path, { type: sample.mime });
}
"""


def samples_ts(manifest: dict[str, Any]) -> str:
    body = json.dumps(manifest["samples"], ensure_ascii=False, indent=2)
    return TS_HEADER + f"export const SAMPLES: Sample[] = {body};\n" + TS_FOOTER


def outputs(seed: int = DEFAULT_SEED) -> dict[Path, bytes]:
    files = build(seed)
    out: dict[Path, bytes] = {}
    for name, payload in files.items():
        out[OUT_DIR / name] = payload
        out[PUBLIC_DIR / name] = payload
    out[TS_PATH] = samples_ts(json.loads(files["manifest.json"])).encode("utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--check", action="store_true", help="fail if committed files differ (PNG excluded)"
    )
    args = parser.parse_args(argv)
    stale = []
    for path, payload in outputs(args.seed).items():
        if args.check:
            if path.suffix != ".png" and (not path.exists() or path.read_bytes().replace(b"\r\n", b"\n") != payload):
                stale.append(path)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    if args.check and stale:
        print("stale:", *[str(p.relative_to(ROOT)) for p in stale], sep="\n  ")
        return 1
    if not args.check:
        total = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file())
        print(
            f"wrote {OUT_DIR.relative_to(ROOT)} ({total / 1024:.0f} KiB) + public copy + {TS_PATH.relative_to(ROOT)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
