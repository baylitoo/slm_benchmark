// Answer verification (POST /v1/security/verify, /v1/security/verify/extraction).

import { request } from "./core";
import type { DeploymentRecord, StoreEntry } from "./serving";

export type VerifyMethod = "auto" | "lexical" | "nli" | "llm";
export type ClaimVerdict = "supported" | "contradicted" | "unsupported";

export interface VerifySource {
  id: string;
  text: string;
}

export interface VerifyEvidence {
  source_id: string;
  quote: string;
  start: number;
  end: number;
}

export interface VerifiedClaim {
  index: number;
  text: string;
  /** Offsets of the claim inside the submitted answer. */
  start: number;
  end: number;
  verdict: ClaimVerdict;
  score: number;
  /** Checker that settled it: lexical | nli | llm. */
  method: string;
  evidence: VerifyEvidence[];
}

export interface VerifyResult {
  claims: VerifiedClaim[];
  grounded_ratio: number;
  counts: Record<ClaimVerdict, number>;
  methods: string[];
  /** Escalations that failed under `auto` (the claim kept its cheaper verdict). */
  warnings?: string[];
}

export interface VerifyRequest {
  answer: string;
  sources: VerifySource[];
  method?: VerifyMethod;
  /** Chat deployment used as LLM judge (the reranker when method is "nli"). */
  model?: string;
  /** Reranker / cross-encoder deployment used for the nli check. */
  nli_model?: string;
  nli_threshold?: number;
}

export function verifyAnswer(body: VerifyRequest): Promise<VerifyResult> {
  return request<VerifyResult>("/v1/security/verify", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export interface FieldGrounding {
  path: string;
  value: unknown;
  grounded: boolean;
  confidence: number;
  evidence: VerifyEvidence[];
}

export interface ExtractionVerifyResult {
  fields: FieldGrounding[];
  grounded_ratio: number;
}

export function verifyExtraction(body: {
  result: unknown;
  source_text: string;
  match_threshold?: number;
}): Promise<ExtractionVerifyResult> {
  return request<ExtractionVerifyResult>("/v1/security/verify/extraction", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** Split deployments into reranker (nli) and chat (judge) candidates. */
export function partitionVerifierDeployments(
  deployments: DeploymentRecord[],
  store: StoreEntry[] | null | undefined,
): { rerankers: DeploymentRecord[]; judges: DeploymentRecord[] } {
  const byName = new Map((store ?? []).map((e) => [e.name, e]));
  const rerankers: DeploymentRecord[] = [];
  const judges: DeploymentRecord[] = [];
  for (const d of deployments) {
    // Minted record names differ from the store name the group/alias keeps.
    const entry =
      byName.get(d.replica_group || d.spec?.launch?.alias || "") ?? byName.get(d.spec?.name ?? "");
    const runtime = d.spec?.launch?.runtime ?? "";
    if (entry?.reranker || runtime === "multi_vector") rerankers.push(d);
    else if (
      !entry?.decision &&
      !entry?.embedding &&
      !entry?.analyzer &&
      !["encoder", "dense_embedding"].includes(runtime)
    )
      judges.push(d);
  }
  return { rerankers, judges };
}
