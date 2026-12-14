"""Factur-X, UBL and CII e-invoices: parse, validate, generate (/v1/documents/einvoice)."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ValidationError

from docie_bench.platform.documents.einvoice.cii import generate_cii
from docie_bench.platform.documents.einvoice.model import XMP_CONFORMANCE, Invoice, Profile
from docie_bench.platform.documents.einvoice.parsing import ParsedDocument, parse_document
from docie_bench.platform.documents.einvoice.pdf import MAX_PDF_BYTES, build_facturx_pdf
from docie_bench.platform.documents.einvoice.validator import ValidationReport, validate_invoice
from docie_bench.platform.documents.einvoice.xmlutil import EInvoiceError

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])


class ParseResponse(ParsedDocument):
    validation: ValidationReport | None = None


class ValidateRequest(BaseModel):
    invoice: Invoice
    profile: Profile | None = None


class ExtractResponse(BaseModel):
    source: Literal["factur-x", "extraction"]
    invoice: Invoice
    validation: ValidationReport
    model_profile: str | None = None
    latency_ms: int | None = None
    notes: list[str] = []


class GenerateRequest(BaseModel):
    invoice: Invoice
    profile: Profile = Profile.EN16931
    output: Literal["xml", "pdf"] = "xml"


async def _read(file: Any) -> bytes:
    data: bytes = await file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 30 MB")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    return data


def _parse(data: bytes) -> ParseResponse:
    try:
        parsed = parse_document(data)
    except EInvoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    validation = validate_invoice(parsed.invoice, parsed.profile) if parsed.invoice else None
    return ParseResponse(**parsed.model_dump(), validation=validation)


@router.post("/einvoice/parse", response_model=ParseResponse)
async def parse_einvoice(file: Annotated[UploadFile, File()]) -> ParseResponse:
    """Detect the format (Factur-X PDF, CII, UBL, plain PDF), read and validate the invoice."""
    return _parse(await _read(file))


@router.post(
    "/einvoice/validate",
    response_model=ValidationReport,
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                },
                "application/json": {"schema": {"$ref": "#/components/schemas/ValidateRequest"}},
            }
        }
    },
)
async def validate_einvoice(request: Request) -> ValidationReport:
    """Check an e-invoice file (multipart ``file``) or an invoice model (JSON) against EN 16931."""
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise HTTPException(status_code=422, detail="Missing 'file' part")
        parsed = _parse(await _read(upload))
        if parsed.validation is None:
            raise HTTPException(
                status_code=422,
                detail="No invoice XML found in the PDF; use /v1/documents/einvoice/extract",
            )
        return parsed.validation
    try:
        body = ValidateRequest.model_validate(await request.json())
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid invoice: {exc}") from exc
    return validate_invoice(body.invoice, body.profile)


@router.post("/einvoice/extract", response_model=ExtractResponse)
async def extract_einvoice(
    file: Annotated[UploadFile, File()],
    deployment: Annotated[str | None, Form()] = None,
    model_profile: Annotated[str | None, Form()] = None,
    ocr_backend: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
) -> ExtractResponse:
    """Build an EN 16931 invoice from a plain PDF or image with an extraction model, validate it.

    A Factur-X PDF short-circuits: its embedded XML is authoritative and no model runs.
    """
    data = await _read(file)
    is_pdf = data.startswith(b"%PDF")
    if is_pdf:
        parsed = _parse(data)
        if parsed.invoice is not None and parsed.validation is not None:
            return ExtractResponse(
                source="factur-x",
                invoice=parsed.invoice,
                validation=parsed.validation,
                notes=["Embedded Factur-X XML found: read directly, no model was run."],
            )
    elif not data.startswith((b"\x89PNG", b"\xff\xd8")):
        raise HTTPException(
            status_code=415,
            detail=(
                "Extraction takes a PDF or an image; "
                "XML invoices go to /v1/documents/einvoice/parse"
            ),
        )

    from docie_bench.platform.documents.einvoice.extraction import (
        invoice_from_extraction,
        run_extraction,
    )
    from docie_bench.serving.placement_resolver import (
        PlacementNotFoundError,
        PlacementNotReadyError,
    )
    from docie_bench.serving.profile_resolver import ProfileResolutionError

    try:
        response = await run_extraction(
            data,
            filename=file.filename or "invoice.pdf",
            deployment=deployment,
            model_profile=model_profile,
            ocr_backend=ocr_backend,
            language=language,
        )
    except PlacementNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PlacementNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ProfileResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    invoice = invoice_from_extraction(response.get("result") or {})
    return ExtractResponse(
        source="extraction",
        invoice=invoice,
        validation=validate_invoice(invoice, Profile.EN16931),
        model_profile=response.get("model_profile"),
        latency_ms=response.get("latency_ms"),
        notes=["Read by a model from the printed invoice: review every field before issuing XML."],
    )


def _summary(inv: Invoice) -> list[str]:
    t = inv.totals
    return [
        f"Invoice {inv.number or ''}  -  {inv.issue_date or ''}",
        f"Seller: {inv.seller.name or ''}  SIREN {inv.seller.siren or '-'}"
        f"  VAT {inv.seller.vat_id or '-'}",
        f"Buyer: {inv.buyer.name or ''}  SIREN {inv.buyer.siren or '-'}",
        "",
        *[
            f"{line.line_id or i}. {line.name or ''}  {line.quantity or ''}"
            f" x {line.net_price or ''}"
            f" = {line.net_amount or ''}"
            for i, line in enumerate(inv.lines, start=1)
        ],
        "",
        f"Total excl. VAT: {t.tax_basis_total or ''} {inv.currency or ''}",
        f"VAT: {t.tax_total or ''}",
        f"Total incl. VAT: {t.grand_total or ''}",
        f"Amount due: {t.due_payable or ''}",
    ]


@router.post(
    "/einvoice/generate",
    responses={200: {"content": {"application/xml": {}, "application/pdf": {}}}},
)
async def generate_einvoice(body: GenerateRequest) -> Response:
    """Serialize an invoice as CII XML (``output=xml``) or a PDF carrying ``factur-x.xml``.

    The PDF has the Factur-X attachment structure and XMP metadata but is not a
    validated PDF/A-3 (header ``X-EInvoice-PDFA: not-validated``). Validation
    counts ride along in ``X-EInvoice-Errors`` / ``X-EInvoice-Warnings``.
    """
    report = validate_invoice(body.invoice, body.profile)
    xml = generate_cii(body.invoice, body.profile)
    stem = re.sub(r"[^A-Za-z0-9._-]", "-", body.invoice.number or "invoice")[:80] or "invoice"
    headers = {
        "X-EInvoice-Errors": str(report.errors),
        "X-EInvoice-Warnings": str(report.warnings),
        "Access-Control-Expose-Headers": (
            "X-EInvoice-Errors, X-EInvoice-Warnings, X-EInvoice-PDFA, Content-Disposition"
        ),
    }
    if body.output == "xml":
        headers["Content-Disposition"] = f'attachment; filename="{stem}.xml"'
        return Response(content=xml, media_type="application/xml", headers=headers)
    pdf = build_facturx_pdf(
        xml,
        lines=_summary(body.invoice),
        conformance=XMP_CONFORMANCE[body.profile],
        title=f"Invoice {body.invoice.number or ''}",
    )
    headers["Content-Disposition"] = f'attachment; filename="{stem}.pdf"'
    headers["X-EInvoice-PDFA"] = "not-validated"
    return Response(content=pdf, media_type="application/pdf", headers=headers)
