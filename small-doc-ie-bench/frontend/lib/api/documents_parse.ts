// Document Intelligence > Parse: strategy listing and multipart parse calls.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import {
  ApiError,
  ApiUnavailable,
  ModelLoading,
  detailOf,
  readBody,
  request,
  unauthorizedError,
} from "./core";

/** Suffixes the parse endpoint transcribes instead of reading as a document. */
export const AUDIO_SUFFIXES = [".wav", ".mp3", ".flac", ".m4a", ".mp4", ".ogg", ".oga", ".opus", ".webm"];

export function isAudioFile(file: File | null): boolean {
  return !!file && AUDIO_SUFFIXES.includes(fileSuffix(file.name));
}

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
  /** Audio only: where the segment sits in the recording, in seconds. */
  start_s?: number | null;
  end_s?: number | null;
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
  /** Audio only: the speech-to-text deployment. */
  model?: string;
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
  if (options.model) form.append("model", options.model);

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
  if (res.status === 202 && body && typeof body === "object") {
    const loading = body as { status?: string; deployment?: string; eta_seconds?: number };
    if (loading.status === "loading") {
      throw new ModelLoading(loading.deployment ?? options.model ?? "model", loading.eta_seconds ?? 0);
    }
  }
  if (res.ok) return body as ParseResult;
  if (res.status === 401) throw unauthorizedError(body);
  throw new ApiError(res.status, detailOf(body, `Parse failed (HTTP ${res.status})`));
}

/** "01:05" for 65 seconds; "?" when unknown. */
export function clock(seconds: number | null | undefined): string {
  if (seconds == null) return "?";
  const whole = Math.floor(seconds);
  return `${String(Math.floor(whole / 60)).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}`;
}

/** Lower-cased suffix of a file name, e.g. ".pdf". */
export function fileSuffix(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}
