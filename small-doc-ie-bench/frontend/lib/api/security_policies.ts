// Per-API-key security policies (src/docie_bench/platform/security/policies_api.py).

import { request } from "./core";

export type CheckAction = "flag" | "block";
export type PiiMode = "none" | "detect" | "anonymize";
export type PiiOperator = "replace" | "mask" | "redact" | "hash";
export type MatchedBy = "key" | "label" | "default";

export interface PolicySpec {
  name: string;
  description: string;
  enabled: boolean;
  priority: number;
  applies_to: { default: boolean; key_ids: string[]; labels: string[]; surfaces: string[] };
  /** `min_verdict`: scored checks only; the guardrail verdict the rule fires from. */
  checks: { guardrail: string; action: CheckAction; min_verdict?: CheckAction }[];
  pii: {
    mode: PiiMode;
    entities: string[];
    operators: Record<string, PiiOperator>;
    action: CheckAction;
  };
  allowed_models: string[];
  max_input_chars: number | null;
  retain_payloads: boolean;
  guard_model: string | null;
  /** Classifier deployment for prompt_injection / jailbreak; null = heuristics only. */
  classifier_model?: string | null;
}

export interface PolicyView extends PolicySpec {
  id: string;
  tenant_id: string;
  created_at: string | null;
  updated_at: string | null;
}

export interface PolicyCatalog {
  checks: { name: string; kind: "builtin" | "encoder"; description: string }[];
  pii_types: string[];
  pii_operators: PiiOperator[];
}

export interface PolicyFinding {
  source: "model" | "length" | "check" | "pii" | "guard";
  name: string;
  action: CheckAction;
  message: string;
}

export interface PolicyDecision {
  action: "allow" | "flag" | "block";
  policy_id: string | null;
  policy: string | null;
  matched_by: MatchedBy | null;
  surface: string | null;
  findings: PolicyFinding[];
  unavailable_checks: string[];
  pii: { type: string; start: number; end: number; operator: string | null }[];
  pii_counts: Record<string, number>;
  output_text: string | null;
  retain_payloads: boolean;
}

export interface EffectivePolicy {
  tenant_id: string;
  key: { id: string; label: string | null } | null;
  policy: PolicyView | null;
  matched_by: MatchedBy | null;
}

export interface SimulateInput {
  text: string;
  model?: string;
  surface?: string;
}

const BASE = "/v1/security/policies";

export function emptyPolicy(): PolicySpec {
  return {
    name: "",
    description: "",
    enabled: true,
    priority: 0,
    applies_to: { default: false, key_ids: [], labels: [], surfaces: [] },
    checks: [],
    pii: { mode: "none", entities: [], operators: {}, action: "flag" },
    allowed_models: [],
    max_input_chars: null,
    retain_payloads: false,
    guard_model: null,
  };
}

export async function listPolicies(): Promise<{ policies: PolicyView[]; scoped_to: string | null }> {
  return request(BASE);
}

export async function getPolicyCatalog(): Promise<PolicyCatalog> {
  return request(`${BASE}/catalog`);
}

export async function createPolicy(spec: PolicySpec, tenantId?: string): Promise<PolicyView> {
  return request(BASE, {
    method: "POST",
    body: JSON.stringify(tenantId ? { ...spec, tenant_id: tenantId } : spec),
  });
}

export async function updatePolicy(id: string, spec: PolicySpec): Promise<PolicyView> {
  return request(`${BASE}/${encodeURIComponent(id)}`, {
    method: "PUT",
    body: JSON.stringify(spec),
  });
}

export async function deletePolicy(id: string): Promise<void> {
  await request(`${BASE}/${encodeURIComponent(id)}`, { method: "DELETE" });
}

/** Evaluate an unsaved draft, so the editor can test before saving. */
export async function simulateDraft(
  policy: PolicySpec,
  input: SimulateInput,
): Promise<PolicyDecision> {
  return request(`${BASE}/simulate`, {
    method: "POST",
    body: JSON.stringify({ policy, ...input }),
  });
}

export async function simulatePolicy(id: string, input: SimulateInput): Promise<PolicyDecision> {
  return request(`${BASE}/${encodeURIComponent(id)}/simulate`, {
    method: "POST",
    body: JSON.stringify(input),
  });
}

/** Which policy governs a key (by id, never the secret); no key = the tenant default. */
export async function getEffectivePolicy(keyId?: string): Promise<EffectivePolicy> {
  const query = keyId ? `?key=${encodeURIComponent(keyId)}` : "";
  return request(`${BASE}/effective${query}`);
}
