// Document Intelligence > Parse: strategy listing and multipart parse calls.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, detailOf, readBody, request, unauthorizedError } from "./core";

export type ParseFormat = "text" | "markdown" | "blocks";

export interface ParseStrategy {
  id: string;
  label: string;
  description: string;
  engine: "library" | "served_model";
  available: boolean;
  reason: string | null;
  /** File suffixes this strategy reads, e.g. ".pdf". */
  accepts: string[];
  outputs: {
    text: boolean;
    layout: boolean;
    markdown: "native" | "derived" | "none";
    confidence: boolean;
  };
  default: boolean;
}

export interface ParseBlock {
  id: string;
  text: string;
  /** [x0, y0, x1, y1] in PDF points (PDF) or pixels (image). */
  bbox: [number, number, number, number] | null;
  kind: "heading" | "line" | "list_item" | "table_row" | "table" | "markup";
  confidence: number | null;
}

export interface ParsePage {
  page: number;
  width: number | null;
  height: number | null;
  text: string | null;
  markdown: string | null;
  blocks: ParseBlock[];
}

export interface ParseResult {
  strategy: string;
  backend_version: string;
  page_count: number;
  pages: ParsePage[];
  text: string | null;
  markdown: string | null;
  latency_ms: number;
  cache_hit: boolean;
  quality: {
    character_count: number;
    block_count: number;
    mean_confidence: number | null;
    low_quality: boolean;
    reasons: string[];
  };
}

export interface ParseOptions {
  strategy: string;
  /** Page range such as "1-3,5"; empty = every page. */
  pages?: string;
  language?: string;
  formats?: ParseFormat[];
}

export function listParseStrategies(): Promise<ParseStrategy[]> {
  return request<ParseStrategy[]>("/v1/documents/parse/strategies");
}

export async function parseDocument(file: File, options: ParseOptions): Promise<ParseResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("strategy", options.strategy);
  if (options.pages?.trim()) form.append("pages", options.pages.trim());
  if (options.language?.trim()) form.append("language", options.language.trim());
  if (options.formats?.length) form.append("formats", options.formats.join(","));

  let res: Response;
  try {
    res = await fetch(`${API_BASE}/v1/documents/parse`, {
      method: "POST",
      body: form,
      headers: { Accept: "application/json", ...authHeader() },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.ok) return body as ParseResult;
  if (res.status === 401) throw unauthorizedError(body);
  throw new ApiError(res.status, detailOf(body, `Parse failed (HTTP ${res.status})`));
}

/** Lower-cased suffix of a file name, e.g. ".pdf". */
export function fileSuffix(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}
