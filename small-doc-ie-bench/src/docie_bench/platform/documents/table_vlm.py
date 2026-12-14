"""Tables read by a deployed vision OCR model, one request per page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from docie_bench.ocr.served_vlm import ServedVLMBackend
from docie_bench.platform.documents.tables import ExtractedTable, TableError, tables_from_markup

MARKDOWN_INSTRUCTION = (
    "Transcribe every table on this page as a GitHub markdown table: a header row, "
    "a separator row, then one row per table row. Keep cell text verbatim. "
    "Output only the tables, nothing else."
)
#: MiniCPM-OCR's documented table task; it answers with an HTML table.
MINICPM_TABLE_INSTRUCTION = "Table Recognition:"


class TableVLMBackend(ServedVLMBackend):
    """Ask a served vision model for the tables on each page."""

    name = "table_vlm"
    source = "minicpm"
    model_env_var = "DOCIE_OCR_MINICPM_MODEL"

    def configured_model(self) -> str:
        from docie_bench.settings import get_settings

        return get_settings().ocr_minicpm_model

    def instruction(self) -> str:
        if self.resolved_model() == self.configured_model():
            return MINICPM_TABLE_INSTRUCTION
        return MARKDOWN_INSTRUCTION

    def resolve(self) -> Any:
        return self._profile()

    def page_tables(self, path: Path, *, pages: list[int] | None) -> list[ExtractedTable]:
        from docie_bench.vision import load_document_images

        profile = self._profile()
        max_pages = max(int(profile.vision_max_pages), 1)
        if pages is not None and len(pages) > max_pages:
            raise TableError(f"vlm reads at most {max_pages} pages per request; narrow `pages`")
        try:
            images = load_document_images(
                path, max_pages=max_pages, pdf_dpi=profile.vision_pdf_dpi, pages=pages
            )
        except ValueError as exc:
            raise TableError(str(exc)) from exc
        instruction = self.instruction()
        tables: list[ExtractedTable] = []
        with httpx.Client(timeout=profile.timeout_seconds) as client:
            for image in images:
                text = self._transcribe(client, profile, image.data_url(), instruction)
                tables.extend(tables_from_markup(text, page=image.page))
        return tables
