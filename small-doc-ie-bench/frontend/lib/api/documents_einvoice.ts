// E-invoicing (Factur-X / CII / UBL, EN 16931): /v1/documents/einvoice/*.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, detailOf, readBody, unauthorizedError } from "./core";

export type EInvoiceProfile = "MINIMUM" | "BASIC WL" | "BASIC" | "EN16931" | "EXTENDED";
export type EInvoiceFormat = "factur-x" | "cii" | "ubl" | "pdf";

export interface EInvoiceAddress {
  line1?: string | null;
  line2?: string | null;
  city?: string | null;
  postcode?: string | null;
  country_code?: string | null;
}

export interface EInvoiceParty {
  name?: string | null;
  siren?: string | null;
  siret?: string | null;
  vat_id?: string | null;
  address: EInvoiceAddress;
}

export interface EInvoiceLine {
  line_id?: string | null;
  name?: string | null;
  quantity?: string | null;
  unit_code?: string | null;
  net_price?: string | null;
  net_amount?: string | null;
  vat_category?: string | null;
  vat_rate?: string | null;
}

export interface EInvoiceVat {
  category?: string | null;
  rate?: string | null;
  basis_amount?: string | null;
  tax_amount?: string | null;
}

export interface EInvoice {
  guideline_id?: string | null;
  number?: string | null;
  issue_date?: string | null;
  type_code?: string | null;
  currency?: string | null;
  seller: EInvoiceParty;
  buyer: EInvoiceParty;
  lines: EInvoiceLine[];
  vat_breakdown: EInvoiceVat[];
  totals: {
    line_total?: string | null;
    allowance_total?: string | null;
    charge_total?: string | null;
    tax_basis_total?: string | null;
    tax_total?: string | null;
    grand_total?: string | null;
    prepaid?: string | null;
    due_payable?: string | null;
  };
  payment: {
    iban?: string | null;
    terms?: string | null;
    due_date?: string | null;
  };
  [key: string]: unknown;
}

export interface EInvoiceFinding {
  rule: string;
  severity: "error" | "warning";
  field?: string | null;
  message: string;
  message_fr: string;
}

export interface EInvoiceValidation {
  profile: EInvoiceProfile;
  valid: boolean;
  errors: number;
  warnings: number;
  findings: EInvoiceFinding[];
}

export interface EInvoiceParseResult {
  format: EInvoiceFormat;
  profile: EInvoiceProfile | null;
  guideline_id: string | null;
  attachment_name: string | null;
  attachments: string[];
  invoice: EInvoice | null;
  notes: string[];
  validation: EInvoiceValidation | null;
}

export interface EInvoiceExtractResult {
  source: "factur-x" | "extraction";
  invoice: EInvoice;
  validation: EInvoiceValidation;
  model_profile: string | null;
  latency_ms: number | null;
  notes: string[];
}

async function send<T>(path: string, init: RequestInit, raw = false): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { ...authHeader(), ...(init.headers ?? {}) },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  if (res.ok) return (raw ? res : await readBody(res)) as T;
  const body = await readBody(res);
  if (res.status === 401) throw unauthorizedError(body);
  if ((res.status === 404 || res.status === 501) && !res.headers.get("x-docie-error")) {
    throw new ApiUnavailable(res.status, detailOf(body, "Endpoint not available"));
  }
  throw new ApiError(res.status, detailOf(body, `Request failed (HTTP ${res.status})`));
}

function upload(file: File, fields: Record<string, string | undefined> = {}): FormData {
  const form = new FormData();
  form.append("file", file, file.name);
  for (const [key, value] of Object.entries(fields)) if (value) form.append(key, value);
  return form;
}

export function parseEInvoice(file: File): Promise<EInvoiceParseResult> {
  return send("/v1/documents/einvoice/parse", { method: "POST", body: upload(file) });
}

export function validateEInvoice(
  invoice: EInvoice,
  profile?: EInvoiceProfile | null,
): Promise<EInvoiceValidation> {
  return send("/v1/documents/einvoice/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ invoice, profile: profile ?? undefined }),
  });
}

export function extractEInvoice(
  file: File,
  opts: { deployment?: string } = {},
): Promise<EInvoiceExtractResult> {
  return send("/v1/documents/einvoice/extract", {
    method: "POST",
    body: upload(file, { deployment: opts.deployment }),
  });
}

/** Generated CII XML or Factur-X-structured PDF, as a downloadable blob. */
export async function generateEInvoice(
  invoice: EInvoice,
  output: "xml" | "pdf",
  profile: EInvoiceProfile = "EN16931",
): Promise<{ blob: Blob; filename: string }> {
  const res = await send<Response>(
    "/v1/documents/einvoice/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ invoice, profile, output }),
    },
    true,
  );
  const disposition = res.headers.get("content-disposition") ?? "";
  const match = /filename="([^"]+)"/.exec(disposition);
  return { blob: await res.blob(), filename: match?.[1] ?? `invoice.${output}` };
}
