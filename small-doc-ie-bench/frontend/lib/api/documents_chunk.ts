// Document Intelligence: chunking strategies and POST /v1/documents/chunk.

import { request } from "./core";

export interface ChunkParamSchema {
  type?: string;
  enum?: string[];
  anyOf?: { type?: string }[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  title?: string;
  description?: string;
}

export interface ChunkStrategy {
  name: string;
  label: string;
  description: string;
  needs_embeddings: boolean;
  params_schema: { properties?: Record<string, ChunkParamSchema> };
}

export interface ChunkPageInput {
  page?: number;
  text?: string;
  markdown?: string;
}

export interface ChunkRequest {
  text?: string;
  markdown?: string;
  pages?: ChunkPageInput[];
  strategy: string;
  params?: Record<string, unknown>;
}

export interface DocumentChunk {
  id: string;
  text: string;
  start: number;
  end: number;
  page?: number | null;
  heading_path?: string[] | null;
  tokens_estimate: number;
}

export interface ChunkHistogramBucket {
  lo: number;
  hi: number;
  count: number;
}

export interface ChunkStats {
  strategy: string;
  count: number;
  input_chars: number;
  total_chars: number;
  min_chars: number;
  max_chars: number;
  mean_chars: number;
  median_chars: number;
  total_tokens_estimate: number;
  histogram: ChunkHistogramBucket[];
  elapsed_ms: number;
}

export interface ChunkResponse {
  chunks: DocumentChunk[];
  stats: ChunkStats;
}

export function listChunkStrategies(): Promise<ChunkStrategy[]> {
  return request<ChunkStrategy[]>("/v1/documents/chunk/strategies");
}

export function chunkDocument(body: ChunkRequest): Promise<ChunkResponse> {
  return request<ChunkResponse>("/v1/documents/chunk", {
    method: "POST",
    body: JSON.stringify(body),
  });
}
