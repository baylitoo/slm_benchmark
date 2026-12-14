// Workflow output connectors (/v1/workflows/connectors): webhook, S3 and email
// targets that workflow steps deliver results to. Secrets are write-only.

import { request } from "./core";

export type ConnectorKind = "webhook" | "s3" | "email";

export interface WebhookConfig {
  url: string;
  headers?: Record<string, string>;
  timeout_seconds?: number;
  max_attempts?: number;
}

export interface S3Config {
  bucket: string;
  endpoint_url?: string | null;
  region?: string | null;
  access_key_id?: string | null;
  prefix?: string;
  format?: "json" | "jsonl" | "csv";
}

export interface EmailConfig {
  host: string;
  port?: number;
  security?: "starttls" | "ssl" | "none";
  username?: string | null;
  from_address: string;
  to: string[];
  subject?: string;
  format?: "csv" | "json";
}

export type ConnectorConfig = WebhookConfig | S3Config | EmailConfig;

export interface ConnectorView {
  name: string;
  kind: ConnectorKind;
  description: string;
  config: Record<string, unknown>;
  /** Names of the secrets that are stored; their values are never returned. */
  secrets_set: string[];
  last_status: "succeeded" | "failed" | null;
  last_delivery_at: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface ConnectorList {
  connectors: ConnectorView[];
  encryption_configured: boolean;
  secret_fields: Record<ConnectorKind, string[]>;
  template_variables: string[];
}

export interface ConnectorInput {
  name: string;
  kind: ConnectorKind;
  description?: string;
  config: Record<string, unknown>;
  secrets?: Record<string, string>;
}

export interface ConnectorUpdate {
  description?: string;
  config: Record<string, unknown>;
  /** A blank value keeps the stored secret. */
  secrets?: Record<string, string>;
  clear_secrets?: string[];
}

export interface DeliveryOutcome {
  delivery_id: string;
  status: "succeeded" | "failed";
  attempts: number;
  target: string;
  response_status: number | null;
  bytes: number;
  sha256: string | null;
  duration_ms: number;
  error: string | null;
}

export interface DeliveryView extends Omit<DeliveryOutcome, "delivery_id"> {
  id: string;
  connector: string;
  kind: ConnectorKind;
  test: boolean;
  workflow: string | null;
  run_id: string | null;
  step_id: string | null;
  created_at: string | null;
}

const BASE = "/v1/workflows/connectors";
const enc = encodeURIComponent;

export function listConnectors(): Promise<ConnectorList> {
  return request<ConnectorList>(BASE);
}

export function createConnector(input: ConnectorInput): Promise<ConnectorView> {
  return request<ConnectorView>(BASE, { method: "POST", body: JSON.stringify(input) });
}

export function updateConnector(name: string, input: ConnectorUpdate): Promise<ConnectorView> {
  return request<ConnectorView>(`${BASE}/${enc(name)}`, {
    method: "PUT",
    body: JSON.stringify(input),
  });
}

export function deleteConnector(name: string): Promise<null> {
  return request<null>(`${BASE}/${enc(name)}`, { method: "DELETE" });
}

export function testConnector(name: string): Promise<DeliveryOutcome> {
  return request<DeliveryOutcome>(`${BASE}/${enc(name)}/test`, { method: "POST" });
}

export function listDeliveries(connector?: string, limit = 50): Promise<DeliveryView[]> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (connector) qs.set("connector", connector);
  return request<DeliveryView[]>(`${BASE}/deliveries?${qs}`);
}
