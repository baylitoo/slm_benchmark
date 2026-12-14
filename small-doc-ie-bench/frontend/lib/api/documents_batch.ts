// Document Intelligence > Batch: many files through one operation as a durable job.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { downloadArtifact } from "./benchmark";
import { ApiError, ApiUnavailable, detailOf, readBody, request, unauthorizedError } from "./core";

export type BatchOperationId =
  | "parse"
  | "classify"
  | "tables"
  | "extract"
  | "pii"
  | "anonymize"
  | "redact"
  | "summarize";

export type BatchJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type BatchItemStatus = "pending" | "running" | "done" | "failed" | "cancelled";
export type BatchResultFormat = "jsonl" | "csv" | "zip";

export interface BatchOperation {
  id: BatchOperationId;
  label: string;
  /** False when this platform does not mount the operation's route. */
  available: boolean;
  required: string[];
  pdf_only: boolean;
}

export interface BatchCounts {
  total: number;
  pending: number;
  running: number;
  done: number;
  failed: number;
  cancelled: number;
}

export interface BatchJob {
  id: string;
  name: string;
  operation: BatchOperationId;
  params: Record<string, unknown>;
  source: string;
  status: BatchJobStatus;
  mode: string;
  error: string | null;
  counts: BatchCounts;
  /** Settled files / total, 0..1. */
  progress: number;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface BatchItem {
  position: number;
  filename: string;
  size_bytes: number | null;
  status: BatchItemStatus;
  attempts: number;
  error: string | null;
  result_ref: string | null;
  output_ref: string | null;
  output_name: string | null;
  summary: Record<string, unknown> | null;
  latency_ms: number | null;
  updated_at: string | null;
}

export interface BatchJobDetail extends BatchJob {
  items: BatchItem[];
  items_total: number;
  items_offset: number;
}

export interface StartBatchResponse {
  job: BatchJob;
  mode: "inngest" | "inline";
}

export interface StartBatchInput {
  operation: BatchOperationId;
  params: Record<string, unknown>;
  name?: string;
  files?: File[];
  /** s3://bucket/prefix/ (an enabled bucket) instead of files. */
  sourceUri?: string;
}

const BASE = "/v1/documents/batches";

export function listBatchOperations(): Promise<BatchOperation[]> {
  return request<BatchOperation[]>(`${BASE}/operations`);
}

export function listBatchJobs(limit = 50, offset = 0): Promise<{ jobs: BatchJob[]; total: number }> {
  return request(`${BASE}?limit=${limit}&offset=${offset}`);
}

export function getBatchJob(
  id: string,
  opts: { status?: BatchItemStatus; offset?: number; limit?: number } = {},
): Promise<BatchJobDetail> {
  const query = new URLSearchParams({
    offset: String(opts.offset ?? 0),
    limit: String(opts.limit ?? 100),
  });
  if (opts.status) query.set("status", opts.status);
  return request<BatchJobDetail>(`${BASE}/${encodeURIComponent(id)}?${query}`);
}

export function cancelBatchJob(id: string): Promise<BatchJob> {
  return request<BatchJob>(`${BASE}/${encodeURIComponent(id)}/cancel`, { method: "POST" });
}

export function retryFailedBatchItems(id: string): Promise<StartBatchResponse> {
  return request<StartBatchResponse>(`${BASE}/${encodeURIComponent(id)}/retry-failed`, {
    method: "POST",
  });
}

export async function startBatchJob(input: StartBatchInput): Promise<StartBatchResponse> {
  const form = new FormData();
  form.append("operation", input.operation);
  form.append("params", JSON.stringify(input.params));
  if (input.name?.trim()) form.append("name", input.name.trim());
  if (input.sourceUri?.trim()) form.append("source_uri", input.sourceUri.trim());
  for (const file of input.files ?? []) form.append("files", file);

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${BASE}`, {
      method: "POST",
      body: form,
      headers: { Accept: "application/json", ...authHeader() },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.ok) return body as StartBatchResponse;
  if (res.status === 401) throw unauthorizedError(body);
  if ((res.status === 404 || res.status === 501) && !res.headers.get("x-docie-error")) {
    throw new ApiUnavailable(res.status, detailOf(body, "Endpoint not available"));
  }
  throw new ApiError(res.status, detailOf(body, `Request failed (HTTP ${res.status})`));
}

export function downloadBatchResults(job: Pick<BatchJob, "id" | "name">, format: BatchResultFormat) {
  const safe = job.name.replace(/[^\w.-]+/g, "_").slice(0, 80) || job.id;
  return downloadArtifact(
    `${BASE}/${encodeURIComponent(job.id)}/results?format=${format}`,
    `${safe}.${format}`,
  );
}
