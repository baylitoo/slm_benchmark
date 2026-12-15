// Privacy gateway (src/docie_bench/platform/security/gateway_api.py): per-tenant
// frontier upstreams and an OpenAI-compatible chat proxy that masks personal
// data before the provider and restores it in the answer.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, readBody, request, unauthorizedError } from "./core";

export type UpstreamKind = "openai" | "anthropic" | "mistral" | "openai_compatible";

export interface Upstream {
  id: string;
  name: string;
  kind: UpstreamKind;
  base_url: string;
  default_model: string | null;
  allowed_models: string[];
  /** Drop sampling params the target model rejects (on by default for Anthropic). */
  drop_unsupported_params: boolean;
  /** The key itself is write-only; only its presence and a short hint come back. */
  has_api_key: boolean;
  api_key_hint: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface UpstreamInput {
  name: string;
  kind: UpstreamKind;
  base_url?: string | null;
  /** Omit to keep the stored key, "" to clear it. */
  api_key?: string;
  default_model?: string | null;
  allowed_models: string[];
  drop_unsupported_params?: boolean;
}

export interface UpstreamList {
  upstreams: Upstream[];
  /** False when API_KEY_ENCRYPTION_KEY is unset: saving a key will 503. */
  encryption_configured: boolean;
  default_base_urls: Record<string, string>;
  /** False until the guardrails module is installed: requesting guardrails would 503. */
  guardrails_available: boolean;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

export interface GatewayOptions {
  entity_types?: string[];
  guardrails?: { checks: string[]; model?: string };
  restore?: boolean;
}

export interface GatewayChatBody {
  model?: string;
  messages: ChatMessage[];
  adbi?: GatewayOptions;
}

/**
 * Durations in milliseconds. upstream: waits on the provider only. downstream:
 * time a streaming caller took to read frames. overhead: what the gateway
 * added = total - upstream - downstream.
 */
export interface GatewayTiming {
  mask: number;
  guardrails: number;
  policy: number;
  restore: number;
  /** Egress check, upstream lookup, wire translation. */
  other?: number;
  overhead: number;
  upstream: number;
  /** Time to the provider's first byte. */
  upstream_ttfb?: number;
  /** Streams only. */
  downstream?: number;
  total: number;
  input_chars: number;
  /** characters / 4 */
  input_tokens_estimate: number;
}

export interface GatewayExtension {
  upstream: string;
  model: string;
  masked_counts: Record<string, number>;
  masked_total: number;
  guardrails?: {
    verdict: string;
    flagged: string[];
    model?: { name: string; used: boolean; error: string | null };
  };
  /** Present when a policy sets irreversible operators: values per operator. */
  masked_by_operator?: Record<string, number>;
  policy?: {
    name: string | null;
    action: string;
    matched_by: string | null;
    findings: string[];
    retain_payloads: boolean;
  };
  dropped_params?: string[];
  timing_ms?: GatewayTiming;
}

export interface GatewayCompletion {
  id: string;
  model: string;
  choices: { index: number; message: { role: string; content: string | null }; finish_reason: string }[];
  usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
  adbi_gateway: GatewayExtension;
}

export interface DryRun {
  upstream: string;
  kind: UpstreamKind;
  model: string;
  request: {
    method: string;
    url: string;
    headers: Record<string, string>;
    body: Record<string, unknown>;
  };
  masked_counts: Record<string, number>;
  masked_total: number;
  timing_ms?: GatewayTiming;
}

export interface LatencyLine {
  intercept_ms: number;
  slope_ms_per_1k: number;
}

/** ms = intercept + slope * tokens / 1000, fitted on the measured sizes. */
export interface LatencyFit {
  p50: LatencyLine | null;
  p95: LatencyLine | null;
  points: number;
  /** Largest measured context: beyond it an estimate is an extrapolation. */
  max_tokens: number;
}

export interface BenchmarkCell {
  target_tokens: number;
  status: "measured" | "not_measured" | "failed";
  reason?: string;
  tokens?: number;
  chars?: number;
  messages?: number;
  repetitions?: number;
  p50_ms?: number;
  p95_ms?: number;
  ms_per_1k_tokens?: number | null;
  tokens_per_second?: number | null;
  spans?: number;
  phases_ms?: { guardrails: number; mask: number; restore: number };
}

export interface BenchmarkConfiguration {
  id: string;
  analyzer: "rules" | "rules+model";
  guard_model: string | null;
  guardrails: "off" | "heuristics" | "classifier";
  classifier: string | null;
  max_tokens: number | null;
  /** False for classifier rows: the chat route runs heuristic guardrails only. */
  applies_to_chat: boolean;
  fit: LatencyFit | null;
  results: BenchmarkCell[];
}

export interface BenchmarkRun {
  id: string;
  status: "running" | "completed" | "cancelled" | "failed";
  cancel_requested: boolean;
  progress: { done: number; total: number; current?: { configuration: string; tokens: number } | null };
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  /** Present once the run has results. */
  configurations?: BenchmarkConfiguration[];
  sizes?: number[];
  notes?: string[];
  duration_seconds?: number;
  budget_exhausted?: boolean;
  cancelled?: boolean;
}

export interface BenchmarkOverview {
  /** Last run with results on this server; null before the first one. */
  latest: BenchmarkRun | null;
  current: BenchmarkRun | null;
  /** A failed run more recent than `latest`. */
  failed?: BenchmarkRun | null;
}

const BASE = "/v1/security/gateway";

/** The chat and dry-run routes answer errors OpenAI-style (`{error: {message}}`), not `{detail}`. */
async function gatewayPost<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json", ...authHeader() },
      body: JSON.stringify(body),
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const payload = await readBody(res);
  if (res.ok) return payload as T;
  if (res.status === 401) throw unauthorizedError(payload);
  const error = (payload as { error?: { message?: string }; detail?: unknown } | null) ?? {};
  const message =
    error.error?.message ??
    (typeof error.detail === "string" ? error.detail : JSON.stringify(error.detail ?? payload));
  throw new ApiError(res.status, message || `Request failed (HTTP ${res.status})`);
}

export function gatewayPath(upstream: string): string {
  return `${BASE}/${encodeURIComponent(upstream)}`;
}

export function listUpstreams(): Promise<UpstreamList> {
  return request(`${BASE}/upstreams`);
}

export function createUpstream(body: UpstreamInput): Promise<Upstream> {
  return request(`${BASE}/upstreams`, { method: "POST", body: JSON.stringify(body) });
}

export function updateUpstream(name: string, body: UpstreamInput): Promise<Upstream> {
  return request(`${BASE}/upstreams/${encodeURIComponent(name)}`, {
    method: "PUT",
    body: JSON.stringify(body),
  });
}

export function deleteUpstream(name: string): Promise<null> {
  return request(`${BASE}/upstreams/${encodeURIComponent(name)}`, { method: "DELETE" });
}

/** What the gateway would send to the provider: masked, credentials redacted. No provider call. */
export function dryRunUpstream(name: string, body: GatewayChatBody): Promise<DryRun> {
  return gatewayPost(`${BASE}/upstreams/${encodeURIComponent(name)}/test`, body);
}

export function gatewayChat(name: string, body: GatewayChatBody): Promise<GatewayCompletion> {
  return gatewayPost(`${gatewayPath(name)}/chat/completions`, body);
}

export function getLatencyBenchmark(): Promise<BenchmarkOverview> {
  return request(`${BASE}/benchmark/latest`);
}

/** Starts the benchmark on the server (background, one at a time, no provider call). */
export function startLatencyBenchmark(): Promise<{ run: BenchmarkRun }> {
  return request(`${BASE}/benchmark`, { method: "POST", body: JSON.stringify({}) });
}

export function cancelLatencyBenchmark(id: string): Promise<{ run: BenchmarkRun }> {
  return request(`${BASE}/benchmark/${encodeURIComponent(id)}/cancel`, { method: "POST" });
}
