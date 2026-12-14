// Data retention rules, purge and right-to-erasure requests
// (src/docie_bench/platform/security/retention_api.py). Writes need an
// operator key; reads are scoped to the caller's tenant.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { request } from "./core";

export type EraseAction = "delete" | "redact" | "none";

export interface RetentionRule {
  /** null keeps the data forever. */
  keep_days: number | null;
  legal_hold: boolean;
  updated_at: string | null;
  updated_by: string | null;
  last_purged_at: string | null;
  last_purged_count: number | null;
}

export interface DataClassView {
  name: string;
  description: string;
  available: boolean;
  searchable: boolean;
  erase_action: EraseAction;
  count: number;
  oldest_at: string | null;
  oldest_age_days: number | null;
  rule: RetentionRule;
}

export interface RetentionRules {
  tenant_id: string;
  classes: DataClassView[];
}

export interface RuleUpdate {
  data_class: string;
  keep_days: number | null;
  legal_hold: boolean;
}

export type PurgeSkip = "keep_forever" | "legal_hold" | "unavailable";

export interface PurgeClassResult {
  name: string;
  keep_days: number | null;
  legal_hold: boolean;
  cutoff: string | null;
  eligible: number;
  purged: number;
  skipped: PurgeSkip | null;
}

export interface PurgeResult {
  tenant_id: string;
  dry_run: boolean;
  at: string;
  classes: PurgeClassResult[];
  total_eligible: number;
  total_purged: number;
}

export type IdentifierKind = "email" | "phone" | "name" | "customer_id";

export interface Identifier {
  kind: IdentifierKind;
  value: string;
}

export interface ErasureFinding {
  action: EraseAction;
  count: number;
  truncated: boolean;
  legal_hold: boolean;
  fields: string[];
}

export interface ErasureCertificateLine {
  name: string;
  action: EraseAction;
  found: number;
  erased: number;
}

export interface ErasureCertificate {
  certificate_id: string;
  request_id: string;
  tenant_id: string;
  requested_at: string | null;
  issued_at: string | null;
  operator: string | null;
  identifiers: { kind: IdentifierKind; digest: string }[];
  classes: ErasureCertificateLine[];
  retained_under_legal_hold: string[];
  not_searchable: string[];
  /** Classes whose search hit the reference cap: only partly erased. */
  incomplete_search?: string[];
  total_erased: number;
  sha256: string;
}

export interface ErasureRequest {
  id: string;
  tenant_id: string;
  status: "review" | "completed" | "incomplete";
  created_by: string | null;
  identifiers: { kind: IdentifierKind; digest: string }[];
  findings: Record<string, ErasureFinding>;
  total_found: number;
  created_at: string | null;
  executed_at: string | null;
  executed_by: string | null;
  certificate: ErasureCertificate | null;
}

/** `tenantId` is honoured only for an operator key; others always get their own tenant. */
function tenantQuery(tenantId?: string): string {
  return tenantId ? `?tenant_id=${encodeURIComponent(tenantId)}` : "";
}

function withTenant(tenantId?: string): { tenant_id?: string } {
  return tenantId ? { tenant_id: tenantId } : {};
}

export function getRetentionRules(tenantId?: string): Promise<RetentionRules> {
  return request(`/v1/security/retention/rules${tenantQuery(tenantId)}`);
}

export function saveRetentionRules(
  rules: RuleUpdate[],
  tenantId?: string,
): Promise<RetentionRules> {
  return request("/v1/security/retention/rules", {
    method: "PUT",
    body: JSON.stringify({ rules, ...withTenant(tenantId) }),
  });
}

export function previewPurge(tenantId?: string, dataClasses?: string[]): Promise<PurgeResult> {
  return request("/v1/security/retention/preview", {
    method: "POST",
    body: JSON.stringify({ data_classes: dataClasses ?? null, ...withTenant(tenantId) }),
  });
}

export function runPurge(tenantId?: string, dataClasses?: string[]): Promise<PurgeResult> {
  return request("/v1/security/retention/purge", {
    method: "POST",
    body: JSON.stringify({ data_classes: dataClasses ?? null, ...withTenant(tenantId) }),
  });
}

export async function listErasureRequests(tenantId?: string): Promise<ErasureRequest[]> {
  const body = await request<{ requests: ErasureRequest[] }>(
    `/v1/security/erasure${tenantQuery(tenantId)}`,
  );
  return body.requests;
}

export function createErasureRequest(
  identifiers: Identifier[],
  tenantId?: string,
): Promise<ErasureRequest> {
  return request("/v1/security/erasure", {
    method: "POST",
    body: JSON.stringify({ identifiers, ...withTenant(tenantId) }),
  });
}

export function executeErasureRequest(id: string, tenantId?: string): Promise<ErasureRequest> {
  return request(
    `/v1/security/erasure/${encodeURIComponent(id)}/execute${tenantQuery(tenantId)}`,
    { method: "POST" },
  );
}

/** The signed-off certificate as a downloadable JSON file. */
export async function downloadErasureCertificate(id: string, tenantId?: string): Promise<void> {
  const res = await fetch(
    `${API_BASE}/v1/security/erasure/${encodeURIComponent(id)}/certificate${tenantQuery(tenantId)}`,
    { headers: { ...authHeader() } },
  );
  if (!res.ok) throw new Error(`Certificate download failed (HTTP ${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `erasure-certificate-${id}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
