// Derived helpers over DeploymentRecord/StoreEntry/ModelFamily (live/
// reloadable/selectable classification, model-type resolution), embedding +
// reranker calls, and small display formatters.

import { request } from "./core";
import type { DeploymentRecord, ModelFamily, StoreEntry } from "./serving";

/**
 * A deployment that is live RIGHT NOW: lifecycle `ready` AND a concrete
 * `endpoint`. Mirrors the backend resolver's `_is_live` gate.
 */
export function isLiveDeployment(r: DeploymentRecord): boolean {
  // A node that stopped reporting keeps its last "ready" row; its deployments
  // are not offered as live until it reports again.
  return r.state === "ready" && !!r.endpoint && r.node_reporting !== false;
}

/**
 * The semantic model type of a deployment — what it can be USED for.
 * "chat" (generative SLMs: extraction, agent backing, Playground chat),
 * "encoder" (analyzers: agent guard models), "embedding" (vectors:
 * /v1/embeddings, RAG), "reranker" (relevance scoring: /v1/rerank), "decision"
 * (scored choices: /v1/systemone). Encoder is
 * derived from the launch runtime; embedding/reranker need the family, so pass
 * `embeddingNames`/`rerankerNames` (deployment names whose store family is
 * that family — see embeddingDeploymentNames / rerankerDeploymentNames).
 */
export type DeployedModelType =
  | "chat"
  | "encoder"
  | "embedding"
  | "reranker"
  | "decision"
  | "transcription"
  | "voice";

/**
 * The store model a deployment serves. A node-placed record has a minted name
 * (`<model>-<hex>`), so its store name comes from the group or launch alias.
 */
export function deploymentServedModel(r: DeploymentRecord): string | undefined {
  return r.replica_group || r.spec?.launch?.alias || r.spec?.name || undefined;
}

/** Whether a deployment serves one of `names` (store model names). */
export function deploymentServesAny(
  r: DeploymentRecord,
  names: Set<string> | null | undefined,
): boolean {
  if (!names || names.size === 0) return false;
  const served = deploymentServedModel(r);
  const name = r.spec?.name;
  return (!!served && names.has(served)) || (!!name && names.has(name));
}

export function deploymentModelType(
  r: DeploymentRecord,
  embeddingNames?: Set<string>,
  rerankerNames?: Set<string>,
  decisionNames?: Set<string>,
  transcriptionNames?: Set<string>,
  voiceNames?: Set<string>,
): DeployedModelType {
  // Before the runtime: a Vela decision encoder runs on the encoder runtime
  // but only answers /v1/systemone.
  if (deploymentServesAny(r, decisionNames)) return "decision";
  if (r.spec?.launch?.runtime === "encoder") return "encoder";
  if (deploymentServesAny(r, transcriptionNames)) return "transcription";
  if (deploymentServesAny(r, voiceNames)) return "voice";
  if (r.spec?.launch?.runtime === "dense_embedding") return "embedding";
  if (deploymentServesAny(r, embeddingNames)) return "embedding";
  if (deploymentServesAny(r, rerankerNames)) return "reranker";
  return "chat";
}

/**
 * Deployment names that are embedding models: a store entry whose family is
 * flagged `embedding`. Cross-references the store catalog and the family
 * contracts (the deployment record itself carries no family). A store entry's
 * name equals its store-deployed deployment name.
 */
export function embeddingDeploymentNames(
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): Set<string> {
  const embeddingFamilies = new Set(
    (families ?? []).filter((f) => f.embedding).map((f) => f.name),
  );
  return new Set(
    (store ?? [])
      .filter((e) => e.family && embeddingFamilies.has(e.family))
      .map((e) => e.name),
  );
}

/** Deployment names of text-to-speech models (family flagged `speech`). */
export function voiceDeploymentNames(
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): Set<string> {
  const voice = new Set((families ?? []).filter((f) => f.speech).map((f) => f.name));
  return new Set(
    (store ?? []).filter((e) => e.family && voice.has(e.family)).map((e) => e.name),
  );
}

/** Deployment names of speech-to-text models (family flagged `transcription`). */
export function transcriptionDeploymentNames(
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): Set<string> {
  const speech = new Set((families ?? []).filter((f) => f.transcription).map((f) => f.name));
  return new Set(
    (store ?? []).filter((e) => e.family && speech.has(e.family)).map((e) => e.name),
  );
}

/**
 * Deployment names that are reranker models: a store entry whose family is
 * flagged `reranker` OR `multi_vector`. Both answer on /v1/rerank — a GGUF
 * cross-encoder/ColBERT via llama-server --reranking, a safetensors ColBERT
 * via the multi-vector runtime — so for "what can this deployment be USED
 * for" (the Playground Rerank tab, the Deployments type filter) they are the
 * same thing. Mirrors embeddingDeploymentNames exactly.
 */
/**
 * Deployment names that can answer an extraction schema even though they are
 * served by the encoder runtime: an encoder with a structuring head is still an
 * extractor, and excluding every encoder from the picker hid it.
 */
export function structuringDeploymentNames(
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): Set<string> {
  const structuring = new Set(
    (families ?? []).filter((f) => f.structured_extraction).map((f) => f.name),
  );
  return new Set(
    (store ?? []).filter((e) => e.family && structuring.has(e.family)).map((e) => e.name),
  );
}

export function rerankerDeploymentNames(
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): Set<string> {
  const rerankerFamilies = new Set(
    (families ?? []).filter((f) => f.reranker || f.multi_vector).map((f) => f.name),
  );
  return new Set(
    (store ?? [])
      .filter((e) => e.family && rerankerFamilies.has(e.family))
      .map((e) => e.name),
  );
}

/**
 * Deployment names that are VISION models: a store entry with vision=true
 * (lfm2_vl / nuextract3 / vision_ocr families). The deployment record carries
 * no vision flag, so this cross-references the store catalog. A store entry's
 * name equals its store-deployed deployment name.
 */
export function visionDeploymentNames(
  store: StoreEntry[] | null | undefined,
): Set<string> {
  // A vision decision model reads images but only answers /v1/systemone.
  return new Set((store ?? []).filter((e) => e.vision && !e.decision).map((e) => e.name));
}

/**
 * Deployment names that are decision models (store entry flagged `decision`).
 * They score caller-supplied options on /v1/systemone and never answer chat or
 * an extraction schema, so every chat/extraction picker leaves them out.
 */
export function decisionDeploymentNames(
  store: StoreEntry[] | null | undefined,
): Set<string> {
  return new Set((store ?? []).filter((e) => e.decision).map((e) => e.name));
}

/** Store names whose family executes the repo's own Python (trust_remote_code). */
export function remoteCodeDeploymentNames(
  store: StoreEntry[] | null | undefined,
): Set<string> {
  return new Set((store ?? []).filter((e) => e.trust_remote_code).map((e) => e.name));
}

/** Drop decision deployments from a chat/extraction picker's candidates. */
export function withoutDecisionModels<T extends DeploymentRecord>(
  deployments: T[],
  store: StoreEntry[] | null | undefined,
): T[] {
  const names = decisionDeploymentNames(store);
  return deployments.filter((d) => !deploymentServesAny(d, names));
}

/** Drop every deployment that does not answer chat completions -- decision,
 * speech-to-text and text-to-speech models -- from a chat/extraction picker. */
export function withoutNonChatModels<T extends DeploymentRecord>(
  deployments: T[],
  store: StoreEntry[] | null | undefined,
): T[] {
  const names = new Set(
    (store ?? []).filter((e) => e.decision || e.transcription || e.speech).map((e) => e.name),
  );
  return deployments.filter((d) => !deploymentServesAny(d, names));
}

export type DecisionQuestion =
  | { type: "choice"; instructions?: string; criteria: Record<string, string | null> }
  | { type: "score"; instructions?: string; criteria: string[] }
  | { type: "noul"; instructions?: string; criteria?: { true?: string; false?: string } };

export interface DecisionAnswer {
  type?: string;
  choice?: string;
  score?: number;
  noul?: number;
  legend?: Record<string, string>;
  probabilities?: Record<string, number>;
  confidence?: number;
}

export interface DecisionResponse {
  model?: string;
  answers?: Record<string, DecisionAnswer>;
  usage?: { input_tokens?: number; output_tokens?: number };
  [k: string]: unknown;
}

/** Ask a decision deployment typed questions about a state (POST /v1/systemone). */
export function decide(
  model: string,
  state: unknown,
  questions: Record<string, DecisionQuestion>,
  images?: string[],
): Promise<DecisionResponse> {
  return request<DecisionResponse>("/v1/systemone", {
    method: "POST",
    body: JSON.stringify({
      model,
      state,
      questions,
      ...(images && images.length ? { images } : {}),
    }),
  });
}

/** One embedding vector from GET-shaped /v1/embeddings response. */
export interface EmbeddingResponse {
  data?: { index?: number; embedding?: number[] }[];
  model?: string;
  [k: string]: unknown;
}

/** OpenAI embeddings against an embedding deployment (POST /v1/embeddings). */
export function embed(model: string, input: string | string[]): Promise<EmbeddingResponse> {
  return request<EmbeddingResponse>("/v1/embeddings", {
    method: "POST",
    body: JSON.stringify({ model, input }),
  });
}

export interface RerankResponse {
  results?: { index?: number; relevance_score?: number }[];
  model?: string;
  [k: string]: unknown;
}

/** Rerank documents against a query over a reranker deployment (POST /v1/rerank). */
export function rerank(
  model: string,
  query: string,
  documents: string[],
  topN?: number,
): Promise<RerankResponse> {
  return request<RerankResponse>("/v1/rerank", {
    method: "POST",
    body: JSON.stringify({
      model,
      query,
      documents,
      ...(topN != null ? { top_n: topN } : {}),
    }),
  });
}

/**
 * A deployment a request would AUTO-RELOAD (PR-4 cold-start-on-demand):
 * evicted by the autoloader (`activation === "managed"`) or with a load
 * already in flight (`desired_state === "running"`, still starting). Mirrors
 * the worker's `_autoload_target` gate. Manually stopped deployments stay
 * cold and are deliberately NOT selectable.
 */
export function isAutoReloadable(r: DeploymentRecord): boolean {
  if (isLiveDeployment(r)) return false;
  return r.activation === "managed" || r.spec?.desired_state === "running";
}

/**
 * Deployments the Playground may route an extraction to: live ones, PLUS
 * evicted/loading `managed` ones — sending a request to those triggers the
 * worker's autoload (TTFT = model load time, by design). Requires a
 * `spec.name` (the token the backend resolver keys on). Manually stopped /
 * terminally failed deployments are excluded.
 */
export function selectableDeployments(records: DeploymentRecord[]): DeploymentRecord[] {
  return records.filter(
    (r) => !!r.spec?.name && (isLiveDeployment(r) || isAutoReloadable(r)),
  );
}

export interface ModelPickerOption {
  value: string;
  label: string;
}

/**
 * Picker options that offer a model by its replica group first, which the
 * backend load-balances across replicas, then each replica labelled with its
 * node, which pins that one node. A record that is its own group stays one
 * option under its name. The group is offered only while a replica is live:
 * an evicted record reloads when named, the group does not.
 */
export function modelPickerOptions(records: DeploymentRecord[]): ModelPickerOption[] {
  const groups = new Map<string, DeploymentRecord[]>();
  for (const r of records) {
    const name = r.spec?.name;
    if (!name) continue;
    const group = r.replica_group || name;
    groups.set(group, [...(groups.get(group) ?? []), r]);
  }
  const options: ModelPickerOption[] = [];
  for (const [group, members] of groups) {
    if (members.length === 1 && members[0].spec?.name === group) {
      options.push({ value: group, label: group });
      continue;
    }
    // `store:` because a replica may carry the group's own name, and a bare
    // name resolves to that one record before load balancing is considered.
    const scaled = members.length > 1;
    if (members.some(isLiveDeployment)) {
      options.push({
        value: scaled ? `store:${group}` : group,
        label: scaled ? `${group} · ${members.length} replicas` : group,
      });
    }
    for (const m of members) {
      const name = m.spec?.name as string;
      options.push({ value: name, label: `${name} · on ${m.node_id || "unknown node"}` });
    }
  }
  return options;
}

/** Human-readable byte size, e.g. 1234567 -> "1.2 MB". */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(1)} ${units[unit]}`;
}
