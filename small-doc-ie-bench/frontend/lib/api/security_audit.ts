// AI Security audit log: the per-decision event list and its window summary.

import { request } from "./core";

export interface AuditEvent {
  id: number;
  created_at: string | null;
  api_key_id: string | null;
  action: string;
  verdict: string;
  entity_counts: Record<string, number>;
  latency_ms: number | null;
  input_chars: number | null;
  /** Gateway calls only: what the gateway added, without the provider round trip. */
  overhead_ms?: number | null;
  request_id: string | null;
  node_id: string | null;
}

export interface AuditPage {
  events: AuditEvent[];
  next_cursor: number | null;
  total: number;
}

export interface AuditSummary {
  window: string;
  events: number;
  blocked: number;
  entities_detected: number;
  entities_masked: number;
  by_action: Record<string, number>;
  by_verdict: Record<string, number>;
  by_entity_type: Record<string, number>;
}

export type AuditWindow = "1h" | "24h" | "7d" | "30d";

export interface AuditQuery {
  action?: string;
  verdict?: string;
  /** ISO timestamps; sent in Z form so the offset survives the query string. */
  since?: string;
  until?: string;
  key?: string;
  cursor?: number | null;
  limit?: number;
}

export function listAuditEvents(query: AuditQuery = {}): Promise<AuditPage> {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") params.set(name, String(value));
  }
  const qs = params.toString();
  return request<AuditPage>(`/v1/security/audit${qs ? `?${qs}` : ""}`);
}

export function getAuditSummary(window: AuditWindow = "24h"): Promise<AuditSummary> {
  return request<AuditSummary>(`/v1/security/audit/summary?window=${window}`);
}

const CSV_COLUMNS = [
  "created_at",
  "action",
  "verdict",
  "entities",
  "latency_ms",
  "overhead_ms",
  "input_chars",
  "api_key_id",
  "request_id",
  "node_id",
] as const;

function csvCell(value: unknown): string {
  const text = value == null ? "" : String(value);
  return `"${text.replace(/"/g, '""')}"`;
}

/** CSV of the given events (counts and labels only, like the log itself). */
export function auditEventsToCsv(events: AuditEvent[]): string {
  const lines = [CSV_COLUMNS.join(",")];
  for (const e of events) {
    const entities = Object.entries(e.entity_counts)
      .map(([type, count]) => `${type}:${count}`)
      .join(" ");
    lines.push(
      [
        e.created_at,
        e.action,
        e.verdict,
        entities,
        e.latency_ms,
        e.overhead_ms,
        e.input_chars,
        e.api_key_id,
        e.request_id,
        e.node_id,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}
