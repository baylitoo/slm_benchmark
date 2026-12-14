// Document classification and bundle splitting (POST /v1/documents/classify, /split).

import { request } from "./core";

export type ClassifierBackend = "rules" | "encoder" | "chat";

export interface ClassLabel {
  name: string;
  description?: string | null;
  keywords?: string[];
}

export interface LabelScore {
  label: string;
  score: number;
}

export interface LabelPreset {
  id: string;
  name: string;
  labels: ClassLabel[];
}

export interface PageResult {
  page: number;
  labels: LabelScore[];
  top: string | null;
  chars: number;
}

export interface DocumentSource {
  text?: string;
  content_b64?: string;
  filename?: string;
  labels?: ClassLabel[];
  backend?: ClassifierBackend;
  model?: string;
  multi_label?: boolean;
}

export interface ClassifyResponse {
  backend: string;
  model: string | null;
  multi_label: boolean;
  labels: LabelScore[];
  top: string | null;
  predicted: string[];
  page_count: number;
  pages: PageResult[] | null;
  text_source: string;
  notes: string[];
}

export interface SplitSegment {
  start_page: number;
  end_page: number;
  label: string;
  confidence: number;
  reasons: string[];
  filename: string | null;
  content_b64: string | null;
}

export interface SplitResponse {
  backend: string;
  model: string | null;
  page_count: number;
  segments: SplitSegment[];
  pages: PageResult[];
  text_source: string;
  notes: string[];
}

export function getClassifyPresets(): Promise<LabelPreset[]> {
  return request<LabelPreset[]>("/v1/documents/classify/presets");
}

export function classifyDocument(
  payload: DocumentSource & { per_page?: boolean },
): Promise<ClassifyResponse> {
  return request<ClassifyResponse>("/v1/documents/classify", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function splitDocument(
  payload: DocumentSource & { download?: boolean; min_confidence?: number },
): Promise<SplitResponse> {
  return request<SplitResponse>("/v1/documents/split", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** Save a base64 PDF (a split segment) through a temporary object URL. */
export function downloadPdf(contentB64: string, filename: string): void {
  const bytes = Uint8Array.from(atob(contentB64), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
