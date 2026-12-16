// Workflow triggers: signed webhooks, watched buckets/folders and mailboxes that start
// workflow runs (src/docie_bench/platform/workflows/triggers_api.py).

import { request } from "./core";

export type TriggerKind = "webhook" | "s3_watch" | "folder_watch" | "email_imap" | "email_graph";
export type HookAuth = "hmac" | "api_key";

export interface S3WatchConfig {
  endpoint_url?: string | null;
  bucket: string;
  prefix?: string;
  region?: string;
  access_key_id?: string;
  suffixes?: string[];
  path_style?: boolean;
  fire_existing?: boolean;
}

export interface FolderWatchConfig {
  path: string;
  pattern?: string;
  recursive?: boolean;
  fire_existing?: boolean;
}

/** A Microsoft 365 mailbox read through Microsoft Graph with an app registration. */
export interface GraphMailConfig {
  /** Directory (tenant) id, or its primary domain. */
  tenant: string;
  /** Application (client) id. */
  client_id: string;
  mailbox: string;
  /** A well-known folder name (inbox, archive) or a folder id. */
  folder?: string;
  from_pattern?: string;
  subject_pattern?: string;
  extensions?: string[];
  max_size_mb?: number;
  post_action?: "none" | "mark_read" | "move";
  move_to?: string;
  fire_existing?: boolean;
}

export interface ImapWatchConfig {
  host: string;
  port?: number;
  security?: "tls" | "starttls";
  username: string;
  folder?: string;
  /** Regex searched (case-insensitive) in the From header. */
  from_pattern?: string;
  subject_pattern?: string;
  /** When set, only messages with an attachment of these types start a run. */
  extensions?: string[];
  max_size_mb?: number;
  post_action?: "none" | "mark_seen" | "move";
  move_to?: string;
  fire_existing?: boolean;
}

export interface TriggerView {
  id: string;
  tenant_id: string;
  name: string;
  workflow: string;
  kind: TriggerKind;
  auth: HookAuth | "none";
  enabled: boolean;
  config: Record<string, unknown>;
  input: Record<string, unknown>;
  has_secret: boolean;
  has_credential: boolean;
  /** Webhooks only: path of the public endpoint, relative to the API base. */
  hook_path: string | null;
  baseline_at: string | null;
  last_polled_at: string | null;
  last_fired_at: string | null;
  last_error: string | null;
  fire_count: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface TriggerList {
  triggers: TriggerView[];
  /** False when API_KEY_ENCRYPTION_KEY is unset: signed webhooks cannot be created. */
  encryption_configured: boolean;
  /** Folders the server may watch; empty = folder watching is off. */
  watch_roots: string[];
  signature_header: string;
  timestamp_header: string;
}

export interface TriggerCreate {
  name: string;
  workflow: string;
  kind: TriggerKind;
  auth?: HookAuth;
  enabled?: boolean;
  config?:
    | S3WatchConfig
    | FolderWatchConfig
    | ImapWatchConfig
    | GraphMailConfig
    | Record<string, never>;
  input?: Record<string, unknown>;
  secret_access_key?: string;
  /** email_imap only; stored encrypted, never returned. */
  password?: string;
  /** email_graph only; stored encrypted, never returned. */
  client_secret?: string;
}

export type TriggerUpdate = Partial<Omit<TriggerCreate, "kind">>;

/** `secret` is present only on create and rotate, and only for signed webhooks. */
export interface TriggerWithSecret {
  trigger: TriggerView;
  secret: string | null;
}

export interface TriggerTestResult {
  ok: boolean;
  detail: string;
  event_ids: string[];
  total: number;
  new: number;
  sample: { key: string; size: number; modified: string; new: boolean }[];
}

const BASE = "/v1/workflows/triggers";
const path = (id: string) => `${BASE}/${encodeURIComponent(id)}`;

export function listTriggers(): Promise<TriggerList> {
  return request(BASE);
}

export function createTrigger(body: TriggerCreate): Promise<TriggerWithSecret> {
  return request(BASE, { method: "POST", body: JSON.stringify(body) });
}

export function updateTrigger(id: string, body: TriggerUpdate): Promise<TriggerWithSecret> {
  return request(path(id), { method: "PATCH", body: JSON.stringify(body) });
}

export function deleteTrigger(id: string): Promise<null> {
  return request(path(id), { method: "DELETE" });
}

export function testTrigger(id: string): Promise<TriggerTestResult> {
  return request(`${path(id)}/test`, { method: "POST" });
}

/** Sign in to a mailbox and count its messages, before the trigger exists. */
export function testTriggerConnection(
  body:
    | { kind?: "email_imap"; config: ImapWatchConfig; password: string }
    | { kind: "email_graph"; config: GraphMailConfig; client_secret: string },
): Promise<TriggerTestResult> {
  return request(`${BASE}/test-connection`, {
    method: "POST",
    body: JSON.stringify({ kind: "email_imap", ...body }),
  });
}

export function rotateTriggerSecret(id: string): Promise<TriggerWithSecret> {
  return request(`${path(id)}/rotate-secret`, { method: "POST" });
}
