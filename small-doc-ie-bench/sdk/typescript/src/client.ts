import { AdbiError, ConflictError } from "./errors.js";
import { HTTP, type Call, type ClientOptions, type RequestOptions } from "./http.js";
import type * as T from "./types.js";

const DEFAULT_FILENAME = "document.pdf";

const seg = (value: string): string => encodeURIComponent(value);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Drop `undefined` so the server applies its own defaults. */
function compact<O extends object>(values: O): Partial<O> {
  return Object.fromEntries(Object.entries(values).filter(([, v]) => v !== undefined)) as Partial<O>;
}

function items<I>(body: unknown, ...keys: string[]): I[] {
  if (Array.isArray(body)) return body as I[];
  if (body && typeof body === "object") {
    for (const key of [...keys, "items", "data"]) {
      const value = (body as Record<string, unknown>)[key];
      if (Array.isArray(value)) return value as I[];
    }
  }
  return [];
}

function fileName(file: T.FileInput, filename?: string): string {
  if (filename) return filename;
  const name = (file as { name?: unknown }).name;
  return typeof name === "string" && name ? name : DEFAULT_FILENAME;
}

function toBlob(file: T.FileInput): Blob {
  if (file instanceof Blob) return file;
  if (file instanceof ArrayBuffer) return new Blob([file]);
  return new Blob([new Uint8Array(file.buffer, file.byteOffset, file.byteLength) as Uint8Array<ArrayBuffer>]);
}

async function toBase64(file: T.FileInput): Promise<string> {
  const bytes = new Uint8Array(await toBlob(file).arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function multipart(file: T.FileInput, filename: string | undefined, fields: Record<string, unknown>): FormData {
  const form = new FormData();
  form.append("file", toBlob(file), fileName(file, filename));
  for (const [key, value] of Object.entries(fields)) {
    if (value !== undefined && value !== null) form.append(key, String(value));
  }
  return form;
}

/** `{text}` or `{content_b64, filename}` for the JSON extraction routes. */
async function source(params: T.ExtractSource): Promise<Record<string, string>> {
  const { file, text, filename } = params;
  if ((file === undefined) === (text === undefined)) {
    throw new AdbiError("pass exactly one of 'file' or 'text'");
  }
  if (text !== undefined) return { text };
  return { content_b64: await toBase64(file as T.FileInput), filename: fileName(file as T.FileInput, filename) };
}

async function sourceBody<P extends T.ExtractSource>(params: P): Promise<Record<string, unknown>> {
  const { file: _file, text: _text, filename: _filename, ...rest } = params;
  return { ...(await source(params)), ...compact(rest) };
}

interface WaitOptions extends RequestOptions {
  /** Give up after this long. Default 10 min. */
  waitTimeoutMs?: number;
  /** Delay between polls. Default 2 s. */
  pollIntervalMs?: number;
}

async function poll<R>(
  fetchOnce: () => Promise<R>,
  finished: (value: R) => boolean,
  describe: (value: R) => string,
  options: WaitOptions,
): Promise<R> {
  const deadline = Date.now() + (options.waitTimeoutMs ?? 600_000);
  for (;;) {
    const value = await fetchOnce();
    if (finished(value)) return value;
    if (Date.now() >= deadline) throw new AdbiError(describe(value));
    if (options.signal?.aborted) throw options.signal.reason ?? new AdbiError("aborted");
    await sleep(options.pollIntervalMs ?? 2000);
  }
}

const STUDIO_DONE = new Set(["completed", "failed", "cancelled"]);
const RUN_DONE = new Set<T.RunStatus>(["succeeded", "failed", "cancelled"]);

abstract class Resource {
  constructor(protected readonly http: HTTP) {}

  protected call<R>(call: Call<R>, options?: RequestOptions): Promise<R> {
    return this.http.run(call, options);
  }
}

export class Extract extends Resource {
  /** Extract a document with a registered schema (multipart upload). */
  file(file: T.FileInput, options: T.ExtractFileOptions & RequestOptions = {}): Promise<T.ExtractionResult> {
    const { filename, signal, timeoutMs, ...fields } = options;
    return this.call(
      { method: "POST", path: "/v1/extract/file", form: multipart(file, filename, fields), retry: true },
      { signal, timeoutMs },
    );
  }

  /** Extract already-OCR'd text. A `dynamic_schema` runs without saving it. */
  text(text: string, params: T.ExtractTextParams = {}, options?: RequestOptions): Promise<T.ExtractionResult> {
    const body = { text, ...compact(params) } as Record<string, unknown>;
    if (params.dynamic_schema !== undefined && body.schema_mode === undefined) body.schema_mode = "dynamic";
    return this.call({ method: "POST", path: "/v1/extract/text", json: body, retry: true }, options);
  }

  /**
   * Stream extraction events; the last one has `type === "result"`.
   * Throws `ModelLoadingError` if the model is cold, `StreamError` on a mid-stream failure.
   */
  async *stream(
    params: T.ExtractStreamParams,
    options?: RequestOptions,
  ): AsyncGenerator<T.ExtractStreamEvent, void, undefined> {
    const json = await sourceBody(params);
    yield* this.http.stream<T.ExtractStreamEvent>({ method: "POST", path: "/v1/extract/stream", json }, options);
  }

  /** Run `stream` to completion and return its final result. */
  async streamResult(params: T.ExtractStreamParams, options?: RequestOptions): Promise<T.ExtractionResult> {
    for await (const event of this.stream(params, options)) {
      if (event.type === "result") return event.result;
    }
    throw new AdbiError("stream ended without a result event");
  }

  /** Queue a durable extraction; poll it with `studioRuns` / `studioWait`. */
  async studio(params: T.StudioExtractParams, options?: RequestOptions): Promise<T.StudioTrigger> {
    const json = await sourceBody(params);
    return this.call({ method: "POST", path: "/v1/studio/extract", json }, options);
  }

  studioRuns(eventId: string, options?: RequestOptions): Promise<T.StudioRun[]> {
    return this.call(
      {
        method: "GET",
        path: `/v1/studio/runs/${seg(eventId)}`,
        retry: true,
        parse: (body) => items<T.StudioRun>(body, "runs"),
      },
      options,
    );
  }

  /** Poll a queued extraction until it completes, fails or is cancelled. */
  async studioWait(eventId: string, options: WaitOptions = {}): Promise<T.StudioRun> {
    const runs = await poll(
      () => this.studioRuns(eventId, options),
      (runs) => runs.length > 0 && STUDIO_DONE.has(String(runs[0]?.status ?? "").toLowerCase()),
      () => `extraction ${eventId} not finished after ${options.waitTimeoutMs ?? 600_000} ms`,
      options,
    );
    return runs[0] as T.StudioRun;
  }
}

const SCHEMAS = "/v1/studio/schemas/dynamic";

export class Schemas extends Resource {
  /** Save under `spec.document_type`; `overwrite` updates an existing one instead of throwing 409. */
  async save(spec: T.DynamicSchema, options: { overwrite?: boolean } & RequestOptions = {}): Promise<T.SavedSchema> {
    const { overwrite, ...request } = options;
    try {
      return await this.call({ method: "POST", path: SCHEMAS, json: spec }, request);
    } catch (error) {
      if (!(error instanceof ConflictError) || !overwrite) throw error;
      return this.call({ method: "PUT", path: `${SCHEMAS}/${seg(spec.document_type)}`, json: spec, retry: true }, request);
    }
  }

  get(name: string, options?: RequestOptions): Promise<T.SavedSchema> {
    return this.call({ method: "GET", path: `${SCHEMAS}/${seg(name)}`, retry: true }, options);
  }

  list(options?: RequestOptions): Promise<T.SavedSchema[]> {
    return this.call(
      { method: "GET", path: SCHEMAS, retry: true, parse: (body) => items<T.SavedSchema>(body, "schemas") },
      options,
    );
  }

  async delete(name: string, options?: RequestOptions): Promise<void> {
    await this.call({ method: "DELETE", path: `${SCHEMAS}/${seg(name)}`, retry: true }, options);
  }
}

export class Completions extends Resource {
  /** OpenAI-compatible chat completion on a deployed model; `stream: true` yields chunks. */
  create(params: T.ChatCompletionParams & { stream?: false }, options?: RequestOptions): Promise<T.ChatCompletion>;
  create(
    params: T.ChatCompletionParams & { stream: true },
    options?: RequestOptions,
  ): AsyncGenerator<T.ChatCompletionChunk, void, undefined>;
  create(
    params: T.ChatCompletionParams & { stream?: boolean },
    options?: RequestOptions,
  ): Promise<T.ChatCompletion> | AsyncGenerator<T.ChatCompletionChunk, void, undefined> {
    const json = compact(params);
    if (params.stream) {
      return this.http.stream<T.ChatCompletionChunk>(
        { method: "POST", path: "/v1/chat/completions", json: { ...json, stream: true } },
        options,
      );
    }
    return this.call({ method: "POST", path: "/v1/chat/completions", json }, options);
  }
}

export class Chat {
  readonly completions: Completions;

  constructor(http: HTTP) {
    this.completions = new Completions(http);
  }
}

export class Embeddings extends Resource {
  create(params: T.EmbeddingParams, options?: RequestOptions): Promise<T.EmbeddingResponse> {
    return this.call({ method: "POST", path: "/v1/embeddings", json: compact(params), retry: true }, options);
  }
}

export class Documents extends Resource {
  /** Document to pages, blocks, text and markdown with a selectable strategy. */
  parse(file: T.FileInput, options: T.ParseOptions & RequestOptions = {}): Promise<T.ParseResult> {
    const { filename, strategy, pages, language, formats, signal, timeoutMs } = options;
    const form = multipart(file, filename, { strategy, pages, language, formats: formats?.join(",") });
    return this.call({ method: "POST", path: "/v1/documents/parse", form, retry: true }, { signal, timeoutMs });
  }

  parseStrategies(options?: RequestOptions): Promise<T.ParseStrategy[]> {
    return this.call({ method: "GET", path: "/v1/documents/parse/strategies", retry: true }, options);
  }

  /** Split `text`, `markdown` or parsed `pages` into retrieval-ready chunks. */
  chunk(params: T.ChunkParams, options?: RequestOptions): Promise<T.ChunkResult> {
    const sources = [params.text, params.markdown, params.pages].filter((v) => v !== undefined);
    if (sources.length !== 1) throw new AdbiError("pass exactly one of 'text', 'markdown' or 'pages'");
    return this.call({ method: "POST", path: "/v1/documents/chunk", json: compact(params), retry: true }, options);
  }

  chunkStrategies(options?: RequestOptions): Promise<T.ChunkStrategy[]> {
    return this.call({ method: "GET", path: "/v1/documents/chunk/strategies", retry: true }, options);
  }

  /** Vectorize texts, chunks, or a file (page images for image/document models, else parse + chunk). */
  async embed(params: T.EmbedParams, options?: RequestOptions): Promise<T.DocumentEmbeddings> {
    const { file, filename, ...rest } = params;
    const given = [params.texts, params.chunks, file].filter((v) => v !== undefined);
    if (given.length !== 1) throw new AdbiError("pass exactly one of 'texts', 'chunks' or 'file'");
    const json: Record<string, unknown> = compact(rest);
    if (file !== undefined) json.file = { filename: fileName(file, filename), content_b64: await toBase64(file) };
    return this.call({ method: "POST", path: "/v1/documents/embed", json, retry: true }, options);
  }

  /** Deployed models that answer embeddings, tagged text / image / document. */
  embedModels(options?: RequestOptions): Promise<T.EmbedModel[]> {
    return this.call({ method: "GET", path: "/v1/documents/embed/models", retry: true }, options);
  }
}

const COLLECTIONS = "/v1/documents/collections";

/** Indexed document collections, hybrid search and cited answers. */
export class Collections extends Resource {
  list(options?: RequestOptions): Promise<T.Collection[]> {
    return this.call(
      { method: "GET", path: COLLECTIONS, retry: true, parse: (body) => items<T.Collection>(body, "collections") },
      options,
    );
  }

  create(params: T.CollectionParams, options?: RequestOptions): Promise<T.Collection> {
    return this.call({ method: "POST", path: COLLECTIONS, json: compact(params) }, options);
  }

  get(name: string, options?: RequestOptions): Promise<T.Collection> {
    return this.call({ method: "GET", path: `${COLLECTIONS}/${seg(name)}`, retry: true }, options);
  }

  update(name: string, params: { description: string }, options?: RequestOptions): Promise<T.Collection> {
    return this.call(
      { method: "PATCH", path: `${COLLECTIONS}/${seg(name)}`, json: params, retry: true },
      options,
    );
  }

  async delete(name: string, options?: RequestOptions): Promise<void> {
    await this.call({ method: "DELETE", path: `${COLLECTIONS}/${seg(name)}`, retry: true }, options);
  }

  /** Upload PDF/TXT/MD files; each is parsed, chunked and embedded in the background (poll `documents`). */
  addDocuments(
    name: string,
    files: T.CollectionUpload | T.CollectionUpload[],
    options?: RequestOptions,
  ): Promise<T.CollectionDocument[]> {
    const form = new FormData();
    for (const upload of Array.isArray(files) ? files : [files]) {
      const { file, filename } = isNamedUpload(upload) ? upload : { file: upload, filename: undefined };
      form.append("files", toBlob(file), fileName(file, filename));
    }
    return this.call({ method: "POST", path: `${COLLECTIONS}/${seg(name)}/documents`, form }, options);
  }

  documents(name: string, options?: RequestOptions): Promise<T.CollectionDocument[]> {
    return this.call(
      { method: "GET", path: `${COLLECTIONS}/${seg(name)}/documents`, retry: true, parse: (b) => items<T.CollectionDocument>(b) },
      options,
    );
  }

  async deleteDocument(name: string, documentId: number, options?: RequestOptions): Promise<void> {
    await this.call(
      { method: "DELETE", path: `${COLLECTIONS}/${seg(name)}/documents/${documentId}`, retry: true },
      options,
    );
  }

  /** Hybrid keyword + vector search, fused and optionally reranked. */
  search(name: string, params: T.SearchParams, options?: RequestOptions): Promise<T.SearchResponse> {
    return this.call(
      { method: "POST", path: `${COLLECTIONS}/${seg(name)}/search`, json: compact(params), retry: true },
      options,
    );
  }

  /** A grounded answer with `[n]` citations; `refused` when nothing relevant is retrieved. */
  ask(name: string, params: T.AskParams, options?: RequestOptions): Promise<T.AskResponse> {
    return this.call({ method: "POST", path: `${COLLECTIONS}/${seg(name)}/ask`, json: compact(params) }, options);
  }
}

function isNamedUpload(upload: T.CollectionUpload): upload is { file: T.FileInput; filename?: string } {
  return !(upload instanceof Blob) && !(upload instanceof ArrayBuffer) && !ArrayBuffer.isView(upload);
}

export class Security extends Resource {
  detectPii(params: T.PiiDetectParams, options?: RequestOptions): Promise<T.PiiDetection> {
    if ((params.text === undefined) === (params.texts === undefined)) {
      throw new AdbiError("pass exactly one of 'text' or 'texts'");
    }
    return this.call({ method: "POST", path: "/v1/security/pii/detect", json: compact(params), retry: true }, options);
  }

  piiEntities(options?: RequestOptions): Promise<T.PiiEntities> {
    return this.call({ method: "GET", path: "/v1/security/pii/entities", retry: true }, options);
  }

  piiModels(options?: RequestOptions): Promise<T.PiiModels> {
    return this.call({ method: "GET", path: "/v1/security/pii/models", retry: true }, options);
  }

  /** Mask personal data; with `reversible: true` keep `vault_token` to restore it. */
  anonymize(params: T.AnonymizeParams, options?: RequestOptions): Promise<T.AnonymizeResult> {
    return this.call({ method: "POST", path: "/v1/security/anonymize", json: compact(params) }, options);
  }

  anonymizeOptions(options?: RequestOptions): Promise<T.AnonymizeOptions> {
    return this.call({ method: "GET", path: "/v1/security/anonymize/options", retry: true }, options);
  }

  deanonymize(params: T.DeanonymizeParams, options?: RequestOptions): Promise<T.DeanonymizeResult> {
    return this.call({ method: "POST", path: "/v1/security/deanonymize", json: params, retry: true }, options);
  }

  /** Injection, jailbreak, secrets, PII-leak and topic checks; worst verdict wins. */
  checkGuardrails(params: T.GuardrailParams, options?: RequestOptions): Promise<T.GuardrailVerdict> {
    return this.call(
      { method: "POST", path: "/v1/security/guardrails/check", json: compact(params), retry: true },
      options,
    );
  }

  guardrailChecks(options?: RequestOptions): Promise<T.GuardrailCheckInfo[]> {
    return this.call({ method: "GET", path: "/v1/security/guardrails/checks", retry: true }, options);
  }

  guardrailModels(options?: RequestOptions): Promise<T.GuardrailModelInfo[]> {
    return this.call({ method: "GET", path: "/v1/security/guardrails/models", retry: true }, options);
  }

  /** One page of security events, newest first; pass `next_cursor` back as `cursor`. */
  audit(filters: T.AuditFilters = {}, options?: RequestOptions): Promise<T.AuditPage> {
    return this.call({ method: "GET", path: "/v1/security/audit", query: { ...filters }, retry: true }, options);
  }

  /** Counts per action, verdict and entity type over `1h`, `24h`, `7d` or `30d`. */
  auditSummary(window = "24h", options?: RequestOptions): Promise<T.AuditSummary> {
    return this.call({ method: "GET", path: "/v1/security/audit/summary", query: { window }, retry: true }, options);
  }
}

const WF = "/v1/workflows";
const SCHED = `${WF}/schedules`;

export class Schedules extends Resource {
  list(options?: RequestOptions): Promise<T.Schedule[]> {
    return this.call({ method: "GET", path: SCHED, retry: true }, options);
  }

  get(scheduleId: string, options?: RequestOptions): Promise<T.Schedule> {
    return this.call({ method: "GET", path: `${SCHED}/${seg(scheduleId)}`, retry: true }, options);
  }

  create(params: T.ScheduleParams, options?: RequestOptions): Promise<T.Schedule> {
    return this.call({ method: "POST", path: SCHED, json: compact(params) }, options);
  }

  update(scheduleId: string, changes: Partial<T.ScheduleParams>, options?: RequestOptions): Promise<T.Schedule> {
    return this.call({ method: "PUT", path: `${SCHED}/${seg(scheduleId)}`, json: compact(changes), retry: true }, options);
  }

  async delete(scheduleId: string, options?: RequestOptions): Promise<void> {
    await this.call({ method: "DELETE", path: `${SCHED}/${seg(scheduleId)}`, retry: true }, options);
  }

  /** Next fire times of a cron expression, without saving anything. */
  preview(
    params: { cron: string; timezone?: string; count?: number },
    options?: RequestOptions,
  ): Promise<T.SchedulePreview> {
    return this.call({ method: "GET", path: `${SCHED}/preview`, query: { ...params }, retry: true }, options);
  }

  /** Run the schedule's workflow now; its cadence is unchanged. */
  trigger(scheduleId: string, options?: RequestOptions): Promise<T.ScheduleTrigger> {
    return this.call({ method: "POST", path: `${SCHED}/${seg(scheduleId)}/trigger` }, options);
  }
}

const TEMPLATES = `${WF}/templates`;

/** Ready-made workflows by industry. */
export class Templates extends Resource {
  list(params: { industry?: T.TemplateIndustry } = {}, options?: RequestOptions): Promise<T.TemplateSummary[]> {
    return this.call(
      {
        method: "GET",
        path: TEMPLATES,
        query: { ...params },
        retry: true,
        parse: (body) => items<T.TemplateSummary>(body, "templates"),
      },
      options,
    );
  }

  /** One template: its workflow, schemas, sample output and recommended models. */
  get(id: string, options?: RequestOptions): Promise<T.WorkflowTemplate> {
    return this.call({ method: "GET", path: `${TEMPLATES}/${seg(id)}`, retry: true }, options);
  }

  /** Save the template as a workflow (named `name`, default the template id) and register its schemas. */
  install(id: string, params: { name?: string } = {}, options?: RequestOptions): Promise<T.TemplateInstallResult> {
    return this.call({ method: "POST", path: `${TEMPLATES}/${seg(id)}/install`, json: compact(params) }, options);
  }
}

export class Workflows extends Resource {
  readonly schedules: Schedules;
  readonly templates: Templates;

  constructor(http: HTTP, schedules: Schedules, templates: Templates) {
    super(http);
    this.schedules = schedules;
    this.templates = templates;
  }

  list(options?: RequestOptions): Promise<T.Workflow[]> {
    return this.call(
      { method: "GET", path: WF, retry: true, parse: (body) => items<T.Workflow>(body, "workflows") },
      options,
    );
  }

  get(name: string, options?: RequestOptions): Promise<T.Workflow> {
    return this.call({ method: "GET", path: `${WF}/${seg(name)}`, retry: true }, options);
  }

  create(spec: T.WorkflowSpec, options?: RequestOptions): Promise<T.Workflow> {
    return this.call({ method: "POST", path: WF, json: spec }, options);
  }

  update(spec: T.WorkflowSpec, options?: RequestOptions): Promise<T.Workflow> {
    return this.call({ method: "PUT", path: `${WF}/${seg(spec.name)}`, json: spec, retry: true }, options);
  }

  /** Create the workflow, or update it if one with that name exists. */
  async save(spec: T.WorkflowSpec, options?: RequestOptions): Promise<T.Workflow> {
    try {
      return await this.create(spec, options);
    } catch (error) {
      if (!(error instanceof ConflictError)) throw error;
      return this.update(spec, options);
    }
  }

  async delete(name: string, options?: RequestOptions): Promise<void> {
    await this.call({ method: "DELETE", path: `${WF}/${seg(name)}`, retry: true }, options);
  }

  /** Check a spec (step kinds, params, references) without saving it. */
  validate(spec: T.WorkflowSpec, options?: RequestOptions): Promise<T.ValidationReport> {
    return this.call({ method: "POST", path: `${WF}/validate`, json: spec, retry: true }, options);
  }

  /** The step kinds a workflow can use, with their params. */
  steps(options?: RequestOptions): Promise<T.JsonObject[]> {
    return this.call({ method: "GET", path: `${WF}/steps`, retry: true }, options);
  }

  /** Start a run (HTTP 202); follow it with `getRun` or `wait`. */
  run(name: string, params: T.StartRunParams = {}, options?: RequestOptions): Promise<T.StartRunResponse> {
    return this.http.run(
      { method: "POST", path: `${WF}/${seg(name)}/runs`, json: { input: {}, ...compact(params) } },
      options,
    );
  }

  runs(filters: T.RunFilters = {}, options?: RequestOptions): Promise<T.WorkflowRun[]> {
    return this.http.run(
      { method: "GET", path: `${WF}/runs`, query: { ...filters }, retry: true, parse: (b) => items<T.WorkflowRun>(b, "runs") },
      options,
    );
  }

  getRun(runId: string, options?: RequestOptions): Promise<T.WorkflowRun> {
    return this.http.run({ method: "GET", path: `${WF}/runs/${seg(runId)}`, retry: true }, options);
  }

  /** Stop a queued or running run before its next step; a finished run is unchanged. */
  cancelRun(runId: string, options?: RequestOptions): Promise<T.WorkflowRun> {
    return this.http.run({ method: "POST", path: `${WF}/runs/${seg(runId)}/cancel`, retry: true }, options);
  }

  /** Poll a run until it succeeds, fails or is cancelled. */
  wait(runId: string, options: WaitOptions = {}): Promise<T.WorkflowRun> {
    return poll(
      () => this.getRun(runId, options),
      (run) => RUN_DONE.has(run.status),
      (run) => `workflow run ${runId} still ${run.status} after ${options.waitTimeoutMs ?? 600_000} ms`,
      options,
    );
  }
}

/**
 * Client for the ADBI AI Platform API.
 *
 * ```ts
 * const adbi = new AdbiClient({ baseUrl: "https://inference.example.com", apiKey: "sk-..." });
 * const result = await adbi.extract.file(pdfBlob, { schema_name: "invoice" });
 * ```
 */
export class AdbiClient {
  readonly extract: Extract;
  readonly schemas: Schemas;
  readonly chat: Chat;
  readonly embeddings: Embeddings;
  readonly documents: Documents;
  readonly collections: Collections;
  readonly security: Security;
  readonly workflows: Workflows;
  readonly schedules: Schedules;
  readonly templates: Templates;
  readonly #http: HTTP;

  constructor(options: ClientOptions = {}) {
    this.#http = new HTTP(options);
    this.extract = new Extract(this.#http);
    this.schemas = new Schemas(this.#http);
    this.chat = new Chat(this.#http);
    this.embeddings = new Embeddings(this.#http);
    this.documents = new Documents(this.#http);
    this.collections = new Collections(this.#http);
    this.security = new Security(this.#http);
    this.schedules = new Schedules(this.#http);
    this.templates = new Templates(this.#http);
    this.workflows = new Workflows(this.#http, this.schedules, this.templates);
  }

  get baseUrl(): string {
    return this.#http.baseUrl;
  }

  rerank(params: T.RerankParams, options?: RequestOptions): Promise<T.RerankResponse> {
    return this.#http.run({ method: "POST", path: "/v1/rerank", json: compact(params), retry: true }, options);
  }
}
