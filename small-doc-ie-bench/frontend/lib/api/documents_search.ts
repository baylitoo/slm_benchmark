// Search & Ask (/v1/documents/collections): collections, background indexing,
// hybrid search and cited answers.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, detailOf, readBody, request, unauthorizedError } from "./core";

export interface SearchCollection {
  name: string;
  description: string;
  embedding_model: string | null;
  chunk_size: number;
  chunk_overlap: number;
  doc_count: number;
  chunk_count: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface CollectionCreate {
  name: string;
  description?: string;
  embedding_model?: string | null;
  chunk_size?: number;
  chunk_overlap?: number;
}

export type IndexStatus = "indexing" | "ready" | "failed";

export interface CollectionDocument {
  id: number;
  filename: string;
  size_bytes: number;
  status: IndexStatus;
  error: string | null;
  pages: number;
  chunk_count: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface SearchHit {
  chunk_id: number;
  document_id: number;
  filename: string;
  page: number;
  text: string;
  snippet: string;
  score: number;
  rerank_score: number | null;
  bm25_rank: number | null;
  vector_rank: number | null;
  signals: string[];
}

export interface SearchResult {
  query: string;
  hits: SearchHit[];
  warnings: string[];
}

export interface AskSource extends SearchHit {
  n: number;
  cited: boolean;
}

export interface AskResult {
  answer: string | null;
  refused: boolean;
  reason: string | null;
  citations: AskSource[];
  sources: AskSource[];
  model: string;
  warnings: string[];
}

const BASE = "/v1/documents/collections";
const path = (name: string) => `${BASE}/${encodeURIComponent(name)}`;

export function listCollections(): Promise<SearchCollection[]> {
  return request<SearchCollection[]>(BASE);
}

export function createCollection(payload: CollectionCreate): Promise<SearchCollection> {
  return request<SearchCollection>(BASE, { method: "POST", body: JSON.stringify(payload) });
}

export function deleteCollection(name: string): Promise<void> {
  return request<void>(path(name), { method: "DELETE" });
}

export function listCollectionDocuments(name: string): Promise<CollectionDocument[]> {
  return request<CollectionDocument[]>(`${path(name)}/documents`);
}

export function deleteCollectionDocument(name: string, id: number): Promise<void> {
  return request<void>(`${path(name)}/documents/${id}`, { method: "DELETE" });
}

/** Multipart upload; bypasses request() so the browser sets the boundary header. */
export async function uploadCollectionDocuments(
  name: string,
  files: File[],
): Promise<CollectionDocument[]> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path(name)}/documents`, {
      method: "POST",
      body: form,
      headers: { Accept: "application/json", ...authHeader() },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.ok) return body as CollectionDocument[];
  if (res.status === 401) throw unauthorizedError(body);
  throw new ApiError(res.status, detailOf(body, `Upload failed (HTTP ${res.status})`));
}

export function searchCollection(
  name: string,
  query: string,
  options: { topK?: number; rerankModel?: string | null } = {},
): Promise<SearchResult> {
  return request<SearchResult>(`${path(name)}/search`, {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: options.topK ?? 8,
      rerank_model: options.rerankModel || null,
    }),
  });
}

export function askCollection(
  name: string,
  question: string,
  model: string,
  options: { topK?: number; rerankModel?: string | null } = {},
): Promise<AskResult> {
  return request<AskResult>(`${path(name)}/ask`, {
    method: "POST",
    body: JSON.stringify({
      question,
      model,
      top_k: options.topK ?? 6,
      rerank_model: options.rerankModel || null,
    }),
  });
}
