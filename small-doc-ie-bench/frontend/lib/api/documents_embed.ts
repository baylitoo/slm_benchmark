// Document Intelligence -- Embed: /v1/documents/embed and its model list.

import { ModelLoading, request } from "./core";

export type EmbedModality = "text" | "image" | "document";

export interface EmbedModel {
  name: string;
  family?: string | null;
  runtime?: string | null;
  modality: EmbedModality;
  state?: string | null;
  ready: boolean;
}

export interface EmbedChunkInput {
  text: string;
  id?: string;
  chunk_id?: string;
  page?: number;
}

export interface EmbedRequest {
  model: string;
  mode?: "auto" | "text" | "pages";
  texts?: string[];
  chunks?: EmbedChunkInput[];
  file?: { filename: string; content_b64: string };
  chunk_size?: number;
  chunk_overlap?: number;
  max_pages?: number;
  return_vectors?: boolean;
}

export interface EmbedItem {
  id: string;
  source: { kind: "text" | "chunk" | "page_image"; page?: number | null; chunk_id?: string | null };
  text?: string | null;
  vector?: number[] | null;
  multi_vector?: number[][] | null;
  multi_vector_shape?: number[] | null;
  norm: number;
}

export interface EmbedResult {
  model: string;
  modality: EmbedModality;
  strategy: "texts" | "chunks" | "parse_chunk" | "page_images";
  dimensions: number;
  items: EmbedItem[];
  latency_ms: number;
  pages_total?: number | null;
  truncated?: boolean;
}

export function listEmbedModels(): Promise<EmbedModel[]> {
  return request<EmbedModel[]>("/v1/documents/embed/models");
}

/** Throws `ModelLoading` when the deployment is cold and the server started it (HTTP 202). */
export async function embedDocuments(body: EmbedRequest): Promise<EmbedResult> {
  const res = await request<EmbedResult | { status?: string; deployment?: string; eta_seconds?: number }>(
    "/v1/documents/embed",
    { method: "POST", body: JSON.stringify(body) },
  );
  if ("status" in res && res.status === "loading") {
    throw new ModelLoading(res.deployment ?? body.model, res.eta_seconds ?? 0);
  }
  return res as EmbedResult;
}

export function cosine(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** Late-interaction score: mean over query vectors of the best cosine against the item's. */
export function maxSim(query: number[][], item: number[][]): number {
  if (!query.length || !item.length) return 0;
  let total = 0;
  for (const q of query) {
    let best = -1;
    for (const d of item) best = Math.max(best, cosine(q, d));
    total += best;
  }
  return total / query.length;
}

/** Similarity between two embedded items, single- or multi-vector. */
export function similarity(query: EmbedItem, item: EmbedItem): number | null {
  const qm = query.multi_vector ?? (query.vector ? [query.vector] : null);
  const im = item.multi_vector ?? (item.vector ? [item.vector] : null);
  if (!qm || !im) return null;
  if (query.vector && item.vector) return cosine(query.vector, item.vector);
  return maxSim(qm, im);
}
