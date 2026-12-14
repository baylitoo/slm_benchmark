// PDF redaction (AI Security): detect PII boxes, review, burn.

import { request } from "./core";

export type RedactAnalyzer = "regex" | "model";
export type BurnMethod = "redact" | "rasterize";

export interface RedactionBox {
  id: string;
  page: number;
  type: string;
  source: "regex" | "model" | "term" | "manual";
  bbox: { x0: number; y0: number; x1: number; y1: number };
}

export interface RedactionReport {
  total: number;
  by_type: Record<string, number>;
  pages: {
    page: number;
    count: number;
    by_type: Record<string, number>;
    regions: { type: string; source: string; bbox: RedactionBox["bbox"] }[];
  }[];
  method: BurnMethod | null;
  residual_words: number | null;
}

export interface RedactPreview {
  mode: "preview";
  pages: { page: number; width: number; height: number; boxes: RedactionBox[] }[];
  report: RedactionReport;
  burn_method: BurnMethod;
  /** Pages whose text could not be placed (rotated or OCR-only): review by hand. */
  unread_pages: number[];
}

export interface RedactedPdf {
  mode: "burn";
  filename: string;
  pdf_b64: string;
  report: RedactionReport;
}

export interface RedactOptions {
  entityTypes?: string[];
  analyzers?: RedactAnalyzer[];
  guardModel?: string;
  terms?: string[];
  ocr?: boolean;
}

function redactBody(contentB64: string, filename: string, opts: RedactOptions) {
  return {
    content_b64: contentB64,
    filename,
    ...(opts.entityTypes ? { entity_types: opts.entityTypes } : {}),
    analyzers: opts.analyzers ?? ["regex"],
    ...(opts.guardModel ? { guard_model: opts.guardModel } : {}),
    terms: opts.terms ?? [],
    ...(opts.ocr === undefined ? {} : { ocr: opts.ocr }),
  };
}

/** Detect the regions to redact, without changing the PDF. */
export function previewRedaction(
  contentB64: string,
  filename: string,
  opts: RedactOptions = {},
): Promise<RedactPreview> {
  return request<RedactPreview>("/v1/security/redact/pdf", {
    method: "POST",
    body: JSON.stringify({ ...redactBody(contentB64, filename, opts), mode: "preview" }),
  });
}

/** Detect and redact in one call. */
export function redactPdf(
  contentB64: string,
  filename: string,
  opts: RedactOptions = {},
): Promise<RedactedPdf> {
  return request<RedactedPdf>("/v1/security/redact/pdf", {
    method: "POST",
    body: JSON.stringify({ ...redactBody(contentB64, filename, opts), mode: "burn" }),
  });
}

/** Burn a reviewed list of boxes out of the PDF. */
export function applyRedaction(
  contentB64: string,
  filename: string,
  boxes: RedactionBox[],
): Promise<RedactedPdf> {
  return request<RedactedPdf>("/v1/security/redact/pdf/apply", {
    method: "POST",
    body: JSON.stringify({ content_b64: contentB64, filename, boxes }),
  });
}

/** A base64 PDF as a downloadable object URL (caller revokes it). */
export function pdfObjectUrl(pdfB64: string): string {
  const bytes = Uint8Array.from(atob(pdfB64), (c) => c.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
}
