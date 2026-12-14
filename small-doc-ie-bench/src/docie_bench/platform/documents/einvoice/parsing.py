"""Format detection and parsing of an uploaded e-invoice (Factur-X PDF, CII XML, UBL XML)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from docie_bench.platform.documents.einvoice import cii, ubl
from docie_bench.platform.documents.einvoice.model import Invoice, Profile, profile_from_guideline
from docie_bench.platform.documents.einvoice.pdf import extract_embedded_files, find_invoice_xml
from docie_bench.platform.documents.einvoice.xmlutil import EInvoiceError, load_xml, local_name

DocumentFormat = Literal["factur-x", "cii", "ubl", "pdf"]


class ParsedDocument(BaseModel):
    format: DocumentFormat
    profile: Profile | None = None
    guideline_id: str | None = None
    attachment_name: str | None = None
    attachments: list[str] = []
    invoice: Invoice | None = None
    notes: list[str] = []


def parse_xml(data: bytes) -> tuple[Literal["cii", "ubl"], Invoice]:
    root = load_xml(data)
    if cii.is_cii(root):
        return "cii", cii.parse_cii(root)
    if ubl.is_ubl(root):
        return "ubl", ubl.parse_ubl(root)
    if local_name(root.tag) == "CrossIndustryDocument":
        raise EInvoiceError(
            "ZUGFeRD 1.0 (CrossIndustryDocument) is not supported; use Factur-X / ZUGFeRD 2.x"
        )
    raise EInvoiceError(
        f"unrecognised XML root element <{local_name(root.tag)}>: expected CII or UBL"
    )


def parse_document(data: bytes) -> ParsedDocument:
    """Detect the format and read the invoice. A PDF without an invoice XML is ``format="pdf"``."""
    if data.lstrip()[:5] == b"%PDF-" or data.startswith(b"%PDF"):
        files = extract_embedded_files(data)
        names = [item.name for item in files]
        attachment = find_invoice_xml(files)
        if attachment is None:
            return ParsedDocument(
                format="pdf",
                attachments=names,
                notes=[
                    "No embedded invoice XML: this is a plain PDF. "
                    "Use extraction to build the invoice."
                ],
            )
        kind, invoice = parse_xml(attachment.data)
        notes = []
        if kind != "cii":
            notes.append("The embedded XML is UBL; Factur-X embeds CII.")
        if attachment.relationship and attachment.relationship not in (
            "Data",
            "Source",
            "Alternative",
        ):
            notes.append(
                f"Unexpected /AFRelationship /{attachment.relationship} on the invoice XML."
            )
        return ParsedDocument(
            format="factur-x",
            profile=profile_from_guideline(invoice.guideline_id),
            guideline_id=invoice.guideline_id,
            attachment_name=attachment.name,
            attachments=names,
            invoice=invoice,
            notes=notes,
        )
    stripped = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped.startswith(b"<"):
        raise EInvoiceError("unsupported file: expected a PDF, CII XML or UBL XML document")
    kind, invoice = parse_xml(data)
    return ParsedDocument(
        format=kind,
        profile=profile_from_guideline(invoice.guideline_id),
        guideline_id=invoice.guideline_id,
        invoice=invoice,
    )
