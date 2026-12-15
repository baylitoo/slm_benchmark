"""Safe XML loading and small value helpers shared by the CII and UBL parsers."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date
from decimal import Decimal, InvalidOperation

MAX_XML_BYTES = 10 * 1024 * 1024


class EInvoiceError(ValueError):
    """The document cannot be read as an e-invoice."""


def load_xml(data: bytes) -> ET.Element:
    """Parse untrusted XML; DTDs and entities are refused outright (no XXE, no entity bombs)."""
    if len(data) > MAX_XML_BYTES:
        raise EInvoiceError("XML document exceeds 10 MB")
    head = data[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in data.upper():
        raise EInvoiceError("XML with a DOCTYPE or ENTITY declaration is not accepted")
    try:
        return ET.fromstring(data)  # noqa: S314 - DTD/ENTITY refused above
    except ET.ParseError as exc:
        raise EInvoiceError(f"not well-formed XML: {exc}") from exc


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def namespace(tag: str) -> str:
    return tag[1:].split("}", 1)[0] if tag.startswith("{") else ""


def text(element: ET.Element | None) -> str | None:
    if element is None or element.text is None:
        return None
    value = element.text.strip()
    return value or None


def decimal(value: str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(value.strip())
    except InvalidOperation:
        return None


_YMD = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})$")


def parse_date(value: str | None) -> date | None:
    """ISO ``YYYY-MM-DD`` (UBL) or ``YYYYMMDD`` (CII format 102)."""
    if not value:
        return None
    match = _YMD.match(value.strip())
    if not match:
        return None
    try:
        return date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:
        return None
