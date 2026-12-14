// Guardrails (AI Security): prompt checks + the recommended classifier catalog.
// Backend: src/docie_bench/platform/security/guardrails_api.py.

import { request } from "./core";

export type GuardrailCheckId =
  | "prompt_injection"
  | "jailbreak"
  | "secrets"
  | "pii_leak"
  | "topic_denylist";

export type GuardrailVerdict = "allow" | "flag" | "block";

export interface GuardrailThresholds {
  flag: number;
  block: number;
}

export interface GuardrailCheckInfo {
  id: GuardrailCheckId;
  name: string;
  description: string;
  layers: string[];
  default_thresholds: GuardrailThresholds;
}

export interface GuardrailModelInfo {
  name: string;
  hf_repo: string;
  task: string;
  checks: string[];
  params: string;
  license: string;
  languages: string[];
  serving: "gliner2_tasks" | "gliner_entities" | "sequence_classifier";
  gated: boolean;
  status: "recommended" | "deployed";
  /** Live deployments serving this model. */
  deployments?: string[];
  note: string;
}

export interface GuardrailCheckRequest {
  text: string;
  checks?: GuardrailCheckId[];
  model?: string;
  thresholds?: Partial<Record<GuardrailCheckId, GuardrailThresholds>>;
  denylist?: string[];
}

export interface GuardrailCheckResult {
  check: GuardrailCheckId;
  verdict: GuardrailVerdict;
  score: number;
  reasons: string[];
  layers: string[];
}

export interface GuardrailCheckResponse {
  verdict: GuardrailVerdict;
  checks: GuardrailCheckResult[];
  latency_ms: number;
  model: { name: string; used: boolean; error: string | null } | null;
}

/** Names of the live classifier deployments in a models listing. */
export function classifierDeployments(models: GuardrailModelInfo[] | null | undefined): string[] {
  const names = new Set<string>();
  for (const model of models ?? []) {
    if (model.serving !== "sequence_classifier") continue;
    for (const name of model.deployments ?? []) names.add(name);
  }
  return [...names].sort();
}

export function getGuardrailChecks(): Promise<GuardrailCheckInfo[]> {
  return request<GuardrailCheckInfo[]>("/v1/security/guardrails/checks");
}

export function getGuardrailModels(): Promise<GuardrailModelInfo[]> {
  return request<GuardrailModelInfo[]>("/v1/security/guardrails/models");
}

export function runGuardrailCheck(body: GuardrailCheckRequest): Promise<GuardrailCheckResponse> {
  return request<GuardrailCheckResponse>("/v1/security/guardrails/check", {
    method: "POST",
    body: JSON.stringify(body),
  });
}
