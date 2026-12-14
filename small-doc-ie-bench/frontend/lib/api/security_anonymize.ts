// AI Security -- anonymize / de-anonymize (src/docie_bench/platform/security/anonymize_api.py).

import { request } from "./core";

export type AnonymizeOperator = "placeholder" | "mask" | "redact" | "hash" | "pseudonymize";

export interface OperatorConfig {
  op: AnonymizeOperator;
  /** mask: characters left visible at the end. */
  keep_last?: number;
  mask_char?: string;
  /** hash: hex characters kept. */
  length?: number;
}

export interface AnonymizeOptions {
  entity_types: string[];
  operators: AnonymizeOperator[];
  reversible_operators: AnonymizeOperator[];
  /** False when API_KEY_ENCRYPTION_KEY is unset: reversible mode will 503. */
  reversible_available: boolean;
  hash_salt_configured: boolean;
  min_ttl_seconds: number;
  max_ttl_seconds: number;
}

export interface AnonymizeRequest {
  text: string;
  entity_types?: string[];
  operators?: Record<string, OperatorConfig>;
  default_operator?: OperatorConfig;
  reversible?: boolean;
  ttl_seconds?: number;
}

export interface AnonymizedItem {
  type: string;
  /** Offsets in the ORIGINAL text. */
  start: number;
  end: number;
  operator: AnonymizeOperator;
  replacement: string;
  reversible: boolean;
}

export interface AnonymizeResult {
  text: string;
  items: AnonymizedItem[];
  vault_token: string | null;
  /** Epoch seconds. */
  expires_at: number | null;
}

export function getAnonymizeOptions(): Promise<AnonymizeOptions> {
  return request("/v1/security/anonymize/options");
}

export function anonymize(body: AnonymizeRequest): Promise<AnonymizeResult> {
  return request("/v1/security/anonymize", { method: "POST", body: JSON.stringify(body) });
}

export function deanonymize(
  text: string,
  vaultToken: string,
): Promise<{ text: string; restored: number }> {
  return request("/v1/security/deanonymize", {
    method: "POST",
    body: JSON.stringify({ text, vault_token: vaultToken }),
  });
}
