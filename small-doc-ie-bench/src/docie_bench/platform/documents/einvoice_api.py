"""Factur-X, UBL and CII e-invoices: parse, validate, generate (/v1/documents/einvoice)."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])
