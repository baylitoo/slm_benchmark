// Summarize / translate / compare (POST /v1/documents/*). Multipart bodies,
// so these bypass request() (which forces a JSON content type) and mirror
// agents.ts's openaiPost for the 202 "model is starting" answer.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import {
  ApiError,
  ApiUnavailable,
  ModelLoading,
  detailOf,
  readBody,
  unauthorizedError,
} from "./core";

export interface ServedModel {
  model: string;
  served_model: string;
  served_by: string | null;
  context_length: number | null;
}

export type SummaryStyle = "brief" | "executive" | "bullet" | "structured";
export type SummaryLength = "short" | "medium" | "long";

export interface SummarizeResult {
  summary: string;
  key_facts: Record<string, unknown> | null;
  style: SummaryStyle;
  length: SummaryLength;
  language: string;
  input_chars: number;
  chunks: number;
  calls: number;
  latency_ms: number;
  model: ServedModel;
  warnings: string[];
}

export interface GlossaryItem {
  term: string;
  source_count: number;
  output_count: number;
  preserved: boolean;
}

export interface TranslateResult {
  translation: string;
  source_language: string;
  target_language: string;
  input_chars: number;
  chunks: number;
  calls: number;
  glossary: GlossaryItem[];
  latency_ms: number;
  model: ServedModel;
  warnings: string[];
}

export interface DiffUnit {
  text: string;
  start: number;
  end: number;
}

export interface InlinePart {
  text: string;
  op: "equal" | "insert" | "delete";
}

export type DiffOp = "equal" | "added" | "removed" | "changed";

export interface DiffRow {
  id: string;
  op: DiffOp;
  left: DiffUnit | null;
  right: DiffUnit | null;
  left_index: number | null;
  right_index: number | null;
  inline_left: InlinePart[];
  inline_right: InlinePart[];
}

export interface SemanticChange {
  category: "amount" | "date" | "party" | "obligation" | "other";
  description: string;
  hunks: string[];
  before: string | null;
  after: string | null;
}

export interface CompareResult {
  granularity: "paragraph" | "sentence";
  stats: { added: number; removed: number; changed: number; unchanged: number; similarity: number };
  rows: DiffRow[];
  changes: SemanticChange[] | null;
  latency_ms: number;
  model: ServedModel | null;
  warnings: string[];
}

/** Text or a file; a file wins when both are given. */
export interface SourceInput {
  text?: string;
  file?: File | null;
}

async function postForm<T>(path: string, form: FormData): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { Accept: "application/json", ...authHeader() },
      body: form,
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.status === 202 && body && typeof body === "object" && "status" in body) {
    const loading = body as { status?: string; deployment?: string; eta_seconds?: number };
    if (loading.status === "loading") {
      throw new ModelLoading(loading.deployment ?? "model", loading.eta_seconds ?? 0);
    }
  }
  if (res.ok) return body as T;
  if (res.status === 401) throw unauthorizedError(body);
  const err =
    body && typeof body === "object" && "error" in body
      ? (body as { error?: { message?: string } }).error
      : undefined;
  if (res.status === 404 && !err) throw new ApiUnavailable(404, detailOf(body, "Endpoint not available"));
  throw new ApiError(res.status, err?.message ?? detailOf(body, `Request failed (HTTP ${res.status})`));
}

// Starlette caps a plain form field at 1 MB; a long paste travels as a file part.
const MAX_FIELD_CHARS = 250_000;

function appendSource(form: FormData, src: SourceInput, fileKey: string, textKey: string) {
  if (src.file) form.append(fileKey, src.file);
  else if (src.text && src.text.length > MAX_FIELD_CHARS) {
    form.append(fileKey, new Blob([src.text], { type: "text/plain" }), "pasted.txt");
  } else if (src.text) form.append(textKey, src.text);
}

export function summarizeDocument(
  src: SourceInput,
  opts: { model: string; style: SummaryStyle; length: SummaryLength; language: string },
): Promise<SummarizeResult> {
  const form = new FormData();
  appendSource(form, src, "file", "text");
  form.append("model", opts.model);
  form.append("style", opts.style);
  form.append("length", opts.length);
  form.append("language", opts.language);
  return postForm("/v1/documents/summarize", form);
}

export function translateDocument(
  src: SourceInput,
  opts: {
    model: string;
    source: string;
    target: string;
    preserveFormatting: boolean;
    glossary: string[];
  },
): Promise<TranslateResult> {
  const form = new FormData();
  appendSource(form, src, "file", "text");
  form.append("model", opts.model);
  form.append("source", opts.source);
  form.append("target", opts.target);
  form.append("preserve_formatting", String(opts.preserveFormatting));
  if (opts.glossary.length) form.append("glossary", JSON.stringify(opts.glossary));
  return postForm("/v1/documents/translate", form);
}

export function compareDocuments(
  original: SourceInput,
  revised: SourceInput,
  opts: { granularity: "paragraph" | "sentence"; model?: string },
): Promise<CompareResult> {
  const form = new FormData();
  appendSource(form, original, "file_a", "text_a");
  appendSource(form, revised, "file_b", "text_b");
  form.append("granularity", opts.granularity);
  if (opts.model) form.append("model", opts.model);
  return postForm("/v1/documents/compare", form);
}
