/**
 * Wire types for the ADBI AI Platform API. Field names match the server
 * (snake_case); responses may carry fields newer than these types.
 */

export type JsonObject = Record<string, unknown>;

/** A document to upload: a `File`/`Blob`, or raw bytes. */
export type FileInput = Blob | ArrayBuffer | ArrayBufferView;

// ---- Extraction ---------------------------------------------------------------

export interface ExtractionValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
}

export interface Usage {
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
}

export interface ExtractionResult {
  request_id: string;
  schema_name: string;
  model_profile: string;
  document_hash: string | null;
  result: JsonObject;
  validation: ExtractionValidation;
  usage?: Usage | null;
  latency_ms: number;
  dynamic_schema?: JsonObject | null;
  routing?: JsonObject | null;
  response_format_style?: string | null;
  queue_wait_ms?: number | null;
  served_by?: JsonObject | null;
  [key: string]: unknown;
}

export type DynamicFieldType = "string" | "date" | "number" | "money" | "object" | "list";

export interface DynamicField {
  name: string;
  type: DynamicFieldType;
  description?: string | null;
  fields?: DynamicField[];
}

/** A runtime extraction schema; saved under its `document_type`. */
export interface DynamicSchema {
  document_type: string;
  fields: DynamicField[];
}

export interface SavedSchema {
  name: string;
  spec: DynamicSchema;
  created_at: string | null;
  updated_at: string | null;
}

export interface ExtractFileOptions {
  filename?: string;
  schema_name?: string;
  model_profile?: string;
  routing_policy?: string;
  ocr_backend?: string;
  language?: string;
}

export interface ExtractTextParams {
  schema_name?: string;
  /** Run an unsaved schema; sets `schema_mode: "dynamic"`. */
  dynamic_schema?: DynamicSchema;
  model_profile?: string;
  routing_policy?: string;
  language?: string;
  document_hash?: string;
  metadata?: Record<string, string>;
  [key: string]: unknown;
}

/** Source for stream/studio extraction: exactly one of `file` or `text`. */
export interface ExtractSource {
  file?: FileInput;
  filename?: string;
  text?: string;
}

export interface ExtractStreamParams extends ExtractSource {
  schema_name?: string;
  dynamic_schema_name?: string;
  deployment?: string;
  model_profile?: string;
  routing_policy?: string;
  ocr_backend?: string;
  language?: string;
  parallel_extraction?: boolean;
  response_format_style?: string;
}

/**
 * One `/v1/extract/stream` frame. `delta` text is a raw live preview and
 * `reset` clears it; only the `result` frame is the answer.
 */
export type ExtractStreamEvent =
  | { type: "phase"; phase: string }
  | { type: "delta"; text: string }
  | { type: "reset" }
  | { type: "result"; result: ExtractionResult };

export interface StudioExtractParams extends ExtractSource {
  schema_name?: string;
  dynamic_schema_name?: string;
  dynamic_schema?: DynamicSchema;
  deployment?: string;
  model_profile?: string;
  routing_policy?: string;
  ocr_backend?: string;
  language?: string;
}

export interface StudioTrigger {
  event_ids: string[];
  channel: string | null;
  topics: string[];
  detail?: string | null;
}

export interface StudioRun {
  run_id?: string;
  /** Inngest casing: `Running`, `Completed`, `Failed`, `Cancelled`. */
  status?: string;
  output?: unknown;
  error?: unknown;
  [key: string]: unknown;
}

// ---- Inference ----------------------------------------------------------------

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool" | (string & {});
  content: unknown;
  [key: string]: unknown;
}

export interface ChatCompletionParams {
  model: string;
  messages: ChatMessage[];
  temperature?: number;
  max_tokens?: number;
  response_format?: JsonObject;
  [key: string]: unknown;
}

export interface ChatCompletion {
  id?: string;
  object?: string;
  created?: number;
  model?: string;
  choices: Array<{ index: number; message: ChatMessage; finish_reason?: string | null }>;
  usage?: Usage | null;
  [key: string]: unknown;
}

export interface ChatCompletionChunk {
  id?: string;
  object?: string;
  model?: string;
  choices: Array<{ index: number; delta: Partial<ChatMessage>; finish_reason?: string | null }>;
  [key: string]: unknown;
}

export interface EmbeddingParams {
  model: string;
  input: string | string[];
  [key: string]: unknown;
}

export interface EmbeddingResponse {
  data: Array<{ index: number; embedding: number[]; object?: string }>;
  model?: string;
  usage?: Usage | null;
  [key: string]: unknown;
}

export interface RerankParams {
  model: string;
  query: string;
  documents: string[];
  top_n?: number;
  [key: string]: unknown;
}

export interface RerankResponse {
  results: Array<{ index: number; relevance_score: number; document?: unknown }>;
  model?: string;
  [key: string]: unknown;
}

// ---- Document Intelligence ----------------------------------------------------

export type ParseFormat = "text" | "markdown" | "blocks";

export interface ParseOptions {
  filename?: string;
  /** A strategy id from `parseStrategies()`; defaults to the server's OCR backend. */
  strategy?: string;
  /** Page range, e.g. `"1-3,5"`. */
  pages?: string;
  language?: string;
  formats?: ParseFormat[];
}

export interface ParseStrategy {
  id: string;
  label: string;
  description: string;
  engine: "library" | "served_model";
  available: boolean;
  reason?: string | null;
  accepts: string[];
  outputs: {
    text: boolean;
    layout: boolean;
    markdown: "native" | "derived" | "none";
    confidence: boolean;
  };
  default: boolean;
}

export interface ParseBlock {
  id: string;
  text: string;
  /** `[x0, y0, x1, y1]` */
  bbox?: number[] | null;
  kind: "heading" | "line" | "list_item" | "table_row" | "table" | "markup";
  confidence?: number | null;
}

export interface ParsePage {
  page: number;
  width?: number | null;
  height?: number | null;
  text?: string | null;
  markdown?: string | null;
  blocks: ParseBlock[];
}

export interface ParseResult {
  strategy: string;
  backend_version: string;
  page_count: number;
  pages: ParsePage[];
  text?: string | null;
  markdown?: string | null;
  latency_ms: number;
  cache_hit: boolean;
  quality: JsonObject;
}

export interface ChunkPageInput {
  page?: number | null;
  text?: string | null;
  markdown?: string | null;
}

/** Exactly one of `text`, `markdown` or `pages`. */
export interface ChunkParams {
  text?: string;
  markdown?: string;
  pages?: ChunkPageInput[];
  /** `fixed`, `sentence`, `markdown`, `hierarchical` or `semantic`. Default `sentence`. */
  strategy?: string;
  params?: JsonObject;
}

export interface Chunk {
  id: string;
  text: string;
  start: number;
  end: number;
  page?: number | null;
  heading_path?: string[] | null;
  tokens_estimate: number;
}

export interface ChunkStats {
  strategy: string;
  count: number;
  input_chars: number;
  total_chars: number;
  min_chars: number;
  max_chars: number;
  mean_chars: number;
  median_chars: number;
  total_tokens_estimate: number;
  histogram: Array<{ lo: number; hi: number; count: number }>;
  elapsed_ms: number;
}

export interface ChunkResult {
  chunks: Chunk[];
  stats: ChunkStats;
}

export interface ChunkStrategy {
  name: string;
  label: string;
  description: string;
  needs_embeddings: boolean;
  params_schema: JsonObject;
}

export type EmbedModality = "text" | "image" | "document";

/** Exactly one of `texts`, `chunks` or `file`. */
export interface EmbedParams {
  /** An embedding deployment from `embedModels()`. */
  model: string;
  /** `pages` embeds page images (image/document models); `text` parses and chunks. Default `auto`. */
  mode?: "auto" | "text" | "pages";
  texts?: string[];
  /** Chunks as `documents.chunk` returns them. */
  chunks?: Array<Pick<Chunk, "text"> & Partial<Chunk> & { chunk_id?: string; page_start?: number }>;
  file?: FileInput;
  filename?: string;
  chunk_size?: number;
  chunk_overlap?: number;
  max_pages?: number;
  return_vectors?: boolean;
}

export interface EmbedItem {
  id: string;
  source: { kind: "text" | "chunk" | "page_image"; page?: number | null; chunk_id?: string | null };
  text?: string | null;
  vector?: number[] | null;
  multi_vector?: number[][] | null;
  multi_vector_shape?: number[] | null;
  norm: number;
}

export interface DocumentEmbeddings {
  model: string;
  modality: EmbedModality;
  strategy: "texts" | "chunks" | "parse_chunk" | "page_images";
  dimensions: number;
  items: EmbedItem[];
  latency_ms: number;
  pages_total?: number | null;
  truncated: boolean;
}

export interface EmbedModel {
  name: string;
  family?: string | null;
  runtime?: string | null;
  modality: EmbedModality;
  state?: string | null;
  ready: boolean;
}

export interface CollectionParams {
  /** Lowercase letters, digits, `-` and `_`; up to 64 characters. */
  name: string;
  description?: string;
  /** Embedding deployment; omit for keyword-only search. */
  embedding_model?: string | null;
  /** 200-8000. Default 1200. */
  chunk_size?: number;
  /** Less than half of `chunk_size`. Default 150. */
  chunk_overlap?: number;
}

export interface Collection {
  name: string;
  description: string;
  embedding_model: string | null;
  chunk_size: number;
  chunk_overlap: number;
  doc_count: number;
  chunk_count: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface CollectionDocument {
  id: number;
  filename: string;
  size_bytes: number;
  /** Indexing state; documents are parsed, chunked and embedded in the background. */
  status: string;
  error: string | null;
  pages: number;
  chunk_count: number;
  created_at: string | null;
  updated_at: string | null;
}

/** A PDF, TXT or MD file to index, optionally with its name. */
export type CollectionUpload = FileInput | { file: FileInput; filename?: string };

export interface SearchParams {
  query: string;
  /** 1-50. Default 8. */
  top_k?: number;
  rerank_model?: string | null;
}

export interface SearchHit {
  chunk_id: number;
  document_id: number;
  filename: string;
  page: number;
  text: string;
  snippet: string;
  score: number;
  rerank_score: number | null;
  bm25_rank: number | null;
  vector_rank: number | null;
  signals: string[];
}

export interface SearchResponse {
  query: string;
  hits: SearchHit[];
  warnings: string[];
}

export interface AskParams {
  question: string;
  /** Chat deployment that writes the answer. */
  model: string;
  /** 1-20. Default 6. */
  top_k?: number;
  rerank_model?: string | null;
}

export interface AskSource extends SearchHit {
  /** The `[n]` marker used in the answer. */
  n: number;
  cited: boolean;
}

export interface AskResponse {
  answer: string | null;
  /** True when nothing relevant was retrieved; `reason` says why. */
  refused: boolean;
  reason: string | null;
  citations: AskSource[];
  sources: AskSource[];
  model: string;
  warnings: string[];
}

// ---- AI Security --------------------------------------------------------------

export type PiiAnalyzer = "regex" | "model";

/** Exactly one of `text` or `texts`. */
export interface PiiDetectParams {
  text?: string;
  texts?: string[];
  entity_types?: string[];
  analyzers?: PiiAnalyzer[];
  /** Encoder deployment for the `model` analyzer. */
  model?: string;
  min_score?: number;
}

export interface PiiSpan {
  type: string;
  start: number;
  end: number;
  text: string;
  score: number;
  analyzer: string;
}

export interface PiiDetection {
  results: Array<{ index: number; spans: PiiSpan[]; counts: Record<string, number> }>;
  counts: Record<string, number>;
  analyzers: string[];
  model: string | null;
  latency_ms: number;
}

export interface PiiEntities {
  analyzers: Array<{
    id: PiiAnalyzer;
    label: string;
    types: Array<{ type: string; description: string }>;
  }>;
}

export interface PiiModels {
  models: Array<{ name: string; model: string }>;
  reason?: string | null;
}

export type AnonymizeOperatorName = "placeholder" | "mask" | "redact" | "hash" | "pseudonymize";

export interface AnonymizeOperator {
  op?: AnonymizeOperatorName;
  /** mask: characters left visible. */
  keep_last?: number;
  mask_char?: string;
  /** hash: hex characters kept. */
  length?: number;
}

export interface AnonymizeParams {
  text: string;
  entity_types?: string[];
  /** Per entity type operator. */
  operators?: Record<string, AnonymizeOperator>;
  default_operator?: AnonymizeOperator | AnonymizeOperatorName;
  /** Seal the mapping in the vault and return a `vault_token` for `deanonymize`. */
  reversible?: boolean;
  ttl_seconds?: number;
}

export interface AnonymizeResult {
  text: string;
  items: Array<{
    type: string;
    start: number;
    end: number;
    operator: AnonymizeOperatorName;
    replacement: string;
    reversible: boolean;
  }>;
  vault_token: string | null;
  expires_at: number | null;
}

export interface AnonymizeOptions {
  entity_types: string[];
  operators: string[];
  reversible_operators: string[];
  reversible_available: boolean;
  hash_salt_configured: boolean;
  min_ttl_seconds: number;
  max_ttl_seconds: number;
}

export interface DeanonymizeParams {
  text: string;
  vault_token: string;
}

export interface DeanonymizeResult {
  text: string;
  restored: number;
}

export type GuardrailCheckId =
  | "prompt_injection"
  | "jailbreak"
  | "secrets"
  | "pii_leak"
  | "topic_denylist";
export type GuardrailVerdictValue = "allow" | "flag" | "block";

export interface GuardrailThresholds {
  flag: number;
  block: number;
}

export interface GuardrailParams {
  text: string;
  checks?: GuardrailCheckId[];
  /** Classifier encoder: a deployment, profile or `store:<name>`. */
  model?: string;
  thresholds?: Partial<Record<GuardrailCheckId, GuardrailThresholds>>;
  denylist?: string[];
}

export interface GuardrailVerdict {
  verdict: GuardrailVerdictValue;
  checks: Array<{
    check: GuardrailCheckId;
    verdict: GuardrailVerdictValue;
    score: number;
    reasons: string[];
    layers: string[];
  }>;
  latency_ms: number;
  model?: { name: string; used: boolean; error?: string | null } | null;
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
  status: "recommended";
  note: string;
}

export interface AuditFilters {
  action?: string;
  verdict?: string;
  /** ISO-8601 timestamp. */
  since?: string;
  until?: string;
  /** Studio-issued API key id. */
  key?: string;
  /** `next_cursor` of the previous page. */
  cursor?: number;
  limit?: number;
}

export interface AuditEvent {
  id: number;
  created_at: string | null;
  api_key_id: string | null;
  action: string;
  verdict: string;
  entity_counts: Record<string, number>;
  latency_ms: number | null;
  input_chars: number | null;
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

// ---- Workflows ----------------------------------------------------------------

export type StepKind =
  | "parse"
  | "chunk"
  | "embed"
  | "extract"
  | "pii_detect"
  | "anonymize"
  | "guardrails"
  | "chat"
  | "agent"
  | "http";

export interface WorkflowStep {
  id: string;
  kind: StepKind;
  params?: JsonObject;
}

export interface WorkflowSpec {
  name: string;
  description?: string;
  steps: WorkflowStep[];
  enabled?: boolean;
}

export interface Workflow extends WorkflowSpec {
  version: number;
  enabled: boolean;
  created_at: string | null;
  updated_at: string | null;
}

export interface ValidationReport {
  valid: boolean;
  errors: Array<{ path: string; message: string }>;
}

export type RunStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface StartRunParams {
  input?: JsonObject;
  /** Run this spec without saving it; wins over the saved definition. */
  spec?: WorkflowSpec;
  trigger?: "manual" | "api";
}

export interface StartRunResponse {
  run_id: string;
  status: RunStatus;
  /** `inngest`: queued as a durable job; `inline`: running in the API process. */
  mode: "inngest" | "inline";
}

export interface StepResult {
  id: string;
  status: RunStatus;
  output?: unknown;
  error?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface WorkflowRun {
  id: string;
  workflow: string;
  status: RunStatus;
  trigger: string;
  input: JsonObject;
  steps: StepResult[];
  created_at: string;
  finished_at?: string | null;
}

export interface RunFilters {
  workflow?: string;
  status?: RunStatus;
  limit?: number;
}

export interface ScheduleParams {
  name: string;
  workflow: string;
  /** Five-field cron expression. */
  cron: string;
  /** IANA zone. Default `UTC`. */
  timezone?: string;
  input?: JsonObject;
  enabled?: boolean;
}

export interface Schedule {
  id: string;
  name: string;
  workflow: string;
  cron: string;
  timezone: string;
  /** Human-readable cadence, e.g. "every day at 06:00". */
  description: string;
  input: JsonObject;
  enabled: boolean;
  next_fire_at: string | null;
  last_fired_at: string | null;
  last_run_id: string | null;
  last_error: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface SchedulePreview {
  cron: string;
  timezone: string;
  description: string;
  next_fire_times: string[];
}

export interface ScheduleTrigger {
  schedule_id: string;
  event_ids: string[];
}

export type TemplateIndustry =
  | "finance"
  | "procurement"
  | "logistics"
  | "banking"
  | "legal"
  | "hr"
  | "support"
  | "privacy"
  | "insurance"
  | "productivity";

export interface TemplateSummary {
  id: string;
  title: string;
  industry: TemplateIndustry;
  summary: string;
  step_kinds: StepKind[];
  schema_names: string[];
  models: string[];
}

export interface WorkflowTemplate {
  id: string;
  title: string;
  industry: TemplateIndustry;
  summary: string;
  description: string;
  inputs: Array<{ name: string; description: string; example: string }>;
  workflow: WorkflowSpec;
  schemas: DynamicSchema[];
  sample_output: JsonObject;
  recommended_models: Array<{ model: string; label: string; role: string }>;
}

export interface TemplateInstallResult {
  template: string;
  workflow: WorkflowSpec;
  schemas: Array<{ name: string; status: "created" | "exists" }>;
}
