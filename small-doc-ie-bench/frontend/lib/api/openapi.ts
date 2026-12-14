// The backend's live OpenAPI document, turned into what the API reference
// renders: operations grouped by product, readable schema field tables,
// example bodies, copyable snippets and the "Try it" request.

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

export interface SchemaObject {
  $ref?: string;
  type?: string | string[];
  title?: string;
  description?: string;
  format?: string;
  contentMediaType?: string;
  enum?: JsonValue[];
  const?: JsonValue;
  default?: JsonValue;
  example?: JsonValue;
  examples?: JsonValue[];
  properties?: Record<string, SchemaObject>;
  required?: string[];
  items?: SchemaObject;
  additionalProperties?: boolean | SchemaObject;
  anyOf?: SchemaObject[];
  oneOf?: SchemaObject[];
  allOf?: SchemaObject[];
  nullable?: boolean;
}

export interface ParameterObject {
  name: string;
  in: "path" | "query" | "header" | "cookie";
  required?: boolean;
  description?: string;
  schema?: SchemaObject;
}

interface MediaObject {
  schema?: SchemaObject;
}

interface OperationObject {
  tags?: string[];
  summary?: string;
  description?: string;
  operationId?: string;
  deprecated?: boolean;
  parameters?: ParameterObject[];
  requestBody?: { required?: boolean; content?: Record<string, MediaObject> };
  responses?: Record<string, { description?: string; content?: Record<string, MediaObject> }>;
}

export interface OpenApiDoc {
  openapi?: string;
  info?: { title?: string; version?: string };
  paths?: Record<string, Record<string, OperationObject | ParameterObject[] | undefined>>;
  components?: { schemas?: Record<string, SchemaObject> };
}

export const PRODUCTS = [
  "Inference",
  "Document Intelligence",
  "AI Security",
  "Workflows",
  "Platform",
  "Core",
] as const;
export type Product = (typeof PRODUCTS)[number];

const HTTP_METHODS = ["get", "post", "put", "patch", "delete"] as const;
// Credentials are explained once in the auth note, not as per-operation inputs.
const AUTH_HEADERS = new Set(["x-api-key", "authorization"]);

export interface ApiOperation {
  id: string;
  method: string;
  path: string;
  summary: string;
  description?: string;
  tag: string;
  product: Product;
  deprecated: boolean;
  parameters: ParameterObject[];
  acceptsBearer: boolean;
  bodyType: string | null;
  bodySchema?: SchemaObject;
  bodyRequired: boolean;
  responses: { status: string; description?: string; contentType?: string; schema?: SchemaObject }[];
}

export async function fetchOpenApi(): Promise<OpenApiDoc> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/openapi.json`, { headers: { Accept: "application/json", ...authHeader() } });
  } catch (e) {
    throw new Error(e instanceof Error ? e.message : "Network error");
  }
  if (!res.ok) throw new Error(`Could not load the API description (HTTP ${res.status})`);
  const doc = (await res.json()) as OpenApiDoc;
  if (!doc || typeof doc !== "object" || !doc.paths) throw new Error("The API description has no paths");
  return doc;
}

// Pre-platform tags and routes that belong to a product line.
const LEGACY_TAGS: Record<string, Product> = {
  chat: "Inference",
  agents: "Inference",
  serving: "Inference",
};

const PATH_PREFIXES: [string, Product][] = [
  ["/v1/chat", "Inference"],
  ["/v1/embeddings", "Inference"],
  ["/v1/rerank", "Inference"],
  ["/v1/models", "Inference"],
  ["/v1/systemone", "Inference"],
  ["/v1/agents", "Inference"],
  ["/v1/serving", "Inference"],
  ["/v1/extract", "Document Intelligence"],
  ["/v1/schemas", "Document Intelligence"],
  ["/v1/reviews", "Document Intelligence"],
  ["/v1/studio/extract", "Document Intelligence"],
  ["/v1/studio/schemas", "Document Intelligence"],
];

function hasPrefix(path: string, prefix: string): boolean {
  return path === prefix || path.startsWith(`${prefix}/`);
}

/** Product tag first, then a known legacy tag, then the path prefix; anything else is Core. */
export function productOf(tags: string[] | undefined, path = ""): Product {
  for (const tag of tags ?? []) {
    if ((PRODUCTS as readonly string[]).includes(tag) && tag !== "Core") return tag as Product;
  }
  for (const tag of tags ?? []) if (LEGACY_TAGS[tag]) return LEGACY_TAGS[tag];
  for (const [prefix, product] of PATH_PREFIXES) if (hasPrefix(path, prefix)) return product;
  return "Core";
}

function pickContent(content: Record<string, MediaObject> | undefined): [string, MediaObject] | null {
  if (!content) return null;
  const types = Object.keys(content);
  const preferred =
    types.find((t) => t === "application/json") ??
    types.find((t) => t.startsWith("multipart/")) ??
    types[0];
  return preferred ? [preferred, content[preferred]] : null;
}

export function listOperations(doc: OpenApiDoc): ApiOperation[] {
  const out: ApiOperation[] = [];
  for (const [path, item] of Object.entries(doc.paths ?? {})) {
    const shared = (item.parameters as ParameterObject[] | undefined) ?? [];
    for (const method of HTTP_METHODS) {
      const op = item[method] as OperationObject | undefined;
      if (!op) continue;
      const byKey = new Map<string, ParameterObject>();
      for (const p of [...shared, ...(op.parameters ?? [])]) byKey.set(`${p.in}:${p.name}`, p);
      const all = [...byKey.values()];
      const body = pickContent(op.requestBody?.content);
      out.push({
        id: `${method.toUpperCase()} ${path}`,
        method: method.toUpperCase(),
        path,
        summary: op.summary || op.operationId || path,
        description: op.description,
        tag: op.tags?.[0] ?? "",
        product: productOf(op.tags, path),
        deprecated: Boolean(op.deprecated),
        parameters: all.filter((p) => !(p.in === "header" && AUTH_HEADERS.has(p.name.toLowerCase()))),
        acceptsBearer: all.some((p) => p.in === "header" && p.name.toLowerCase() === "authorization"),
        bodyType: body ? body[0] : null,
        bodySchema: body?.[1].schema,
        bodyRequired: Boolean(op.requestBody?.required),
        responses: Object.entries(op.responses ?? {}).map(([status, r]) => {
          const c = pickContent(r.content);
          return { status, description: r.description, contentType: c?.[0], schema: c?.[1].schema };
        }),
      });
    }
  }
  return out;
}

export interface OperationSection {
  tag: string;
  operations: ApiOperation[];
}

export interface ProductGroup {
  product: Product;
  sections: OperationSection[];
  count: number;
}

/** Products in a fixed order; inside each, one section per raw tag. Empty products are dropped. */
export function groupByProduct(ops: ApiOperation[]): ProductGroup[] {
  const groups: ProductGroup[] = [];
  for (const product of PRODUCTS) {
    const mine = ops.filter((o) => o.product === product);
    if (mine.length === 0) continue;
    const byTag = new Map<string, ApiOperation[]>();
    for (const op of mine) {
      const key = op.tag === product ? "" : op.tag;
      byTag.set(key, [...(byTag.get(key) ?? []), op]);
    }
    const sections = [...byTag.entries()]
      .sort(([a], [b]) => (a === "" ? -1 : b === "" ? 1 : a.localeCompare(b)))
      .map(([tag, operations]) => ({ tag, operations }));
    groups.push({ product, sections, count: mine.length });
  }
  return groups;
}

export function filterOperations(ops: ApiOperation[], query: string): ApiOperation[] {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (terms.length === 0) return ops;
  return ops.filter((op) => {
    const hay = `${op.method} ${op.path} ${op.summary} ${op.tag} ${op.product}`.toLowerCase();
    return terms.every((t) => hay.includes(t));
  });
}

// ---------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------

export function refName(ref: string): string {
  return ref.split("/").pop() ?? ref;
}

export function resolveRef(doc: OpenApiDoc, ref: string): SchemaObject | undefined {
  if (!ref.startsWith("#/")) return undefined;
  let node: unknown = doc;
  for (const raw of ref.slice(2).split("/")) {
    const part = raw.replace(/~1/g, "/").replace(/~0/g, "~");
    if (!node || typeof node !== "object") return undefined;
    node = (node as Record<string, unknown>)[part];
  }
  return node && typeof node === "object" ? (node as SchemaObject) : undefined;
}

/** Follow `$ref`s, merge `allOf`, and fold `anyOf: [X, null]` into a nullable X. */
export function normalizeSchema(
  doc: OpenApiDoc,
  schema: SchemaObject | undefined,
  seen: ReadonlySet<string> = new Set(),
): { schema: SchemaObject; refName?: string; nullable: boolean; cyclic: boolean } {
  let current: SchemaObject = schema ?? {};
  let name: string | undefined;
  let nullable = Boolean(current.nullable);
  const visited = new Set(seen);
  for (let hops = 0; hops < 16; hops++) {
    if (current.$ref) {
      name = refName(current.$ref);
      if (visited.has(current.$ref)) return { schema: current, refName: name, nullable, cyclic: true };
      visited.add(current.$ref);
      const target = resolveRef(doc, current.$ref);
      const { $ref: _ref, ...siblings } = current;
      current = { ...(target ?? {}), ...siblings };
      continue;
    }
    const variants = current.anyOf ?? current.oneOf;
    if (variants) {
      const nonNull = variants.filter((v) => v.type !== "null");
      if (nonNull.length < variants.length) nullable = true;
      if (nonNull.length === 1) {
        const { anyOf: _a, oneOf: _o, ...rest } = current;
        current = { ...nonNull[0], ...stripEmpty(rest) };
        continue;
      }
    }
    if (current.allOf && current.allOf.length > 0) {
      const { allOf, ...rest } = current;
      const merged: SchemaObject = { ...rest };
      for (const part of allOf) {
        const n = normalizeSchema(doc, part, visited).schema;
        merged.type ??= n.type;
        merged.description ??= n.description;
        if (n.properties) merged.properties = { ...(merged.properties ?? {}), ...n.properties };
        if (n.required) merged.required = [...(merged.required ?? []), ...n.required];
        if (n.items) merged.items ??= n.items;
        if (n.enum) merged.enum ??= n.enum;
      }
      current = merged;
      continue;
    }
    break;
  }
  if (Array.isArray(current.type) && current.type.includes("null")) {
    nullable = true;
    const rest = current.type.filter((t) => t !== "null");
    current = { ...current, type: rest.length === 1 ? rest[0] : rest };
  }
  return { schema: current, refName: name, nullable, cyclic: false };
}

function stripEmpty(obj: SchemaObject): SchemaObject {
  const out: SchemaObject = {};
  for (const [k, v] of Object.entries(obj)) if (v !== undefined) (out as Record<string, unknown>)[k] = v;
  return out;
}

export function isFileSchema(schema: SchemaObject): boolean {
  return schema.type === "string" && (schema.format === "binary" || Boolean(schema.contentMediaType));
}

/** Short human type label: `string`, `integer[]`, `ChunkResult`, `"a" | "b"`, `map<string, number>`, `any`. */
export function typeLabel(doc: OpenApiDoc, schema: SchemaObject | undefined, seen: ReadonlySet<string> = new Set()): string {
  const n = normalizeSchema(doc, schema, seen);
  const s = n.schema;
  let label: string;
  if (n.cyclic) label = n.refName ?? "object";
  else if (s.enum && s.enum.length > 0) label = s.enum.slice(0, 6).map((v) => JSON.stringify(v)).join(" | ") + (s.enum.length > 6 ? " | …" : "");
  else if (s.const !== undefined) label = JSON.stringify(s.const);
  else if (isFileSchema(s)) label = "file";
  else if (s.type === "array") label = `${typeLabel(doc, s.items, seen)}[]`;
  else if (s.anyOf || s.oneOf)
    label = (s.anyOf ?? s.oneOf ?? [])
      .filter((v) => v.type !== "null")
      .map((v) => typeLabel(doc, v, seen))
      .join(" | ");
  else if (s.type === "object" || s.properties) {
    if (n.refName) label = n.refName;
    else if (s.properties) label = "object";
    else if (s.additionalProperties && typeof s.additionalProperties === "object")
      label = `map<string, ${typeLabel(doc, s.additionalProperties, seen)}>`;
    else label = "object";
  } else if (typeof s.type === "string") label = s.format ? `${s.type} (${s.format})` : s.type;
  else if (Array.isArray(s.type)) label = s.type.join(" | ");
  else label = n.refName ?? "any";
  return n.nullable && label !== "any" ? `${label} | null` : label;
}

export interface FieldRow {
  name: string;
  type: string;
  required: boolean;
  description?: string;
  defaultValue?: string;
  /** Present when the field has nested properties; resolved lazily by `fieldRows` on expand. */
  nested?: { schema: SchemaObject; seen: ReadonlySet<string> };
}

/** The object properties a schema exposes (through `$ref`, arrays of objects and nullable wrappers). */
function objectProperties(
  doc: OpenApiDoc,
  schema: SchemaObject | undefined,
  seen: ReadonlySet<string>,
): { props: Record<string, SchemaObject>; required: string[]; seen: Set<string> } | null {
  const n = normalizeSchema(doc, schema, seen);
  if (n.cyclic) return null;
  const visited = new Set(seen);
  if (schema?.$ref) visited.add(schema.$ref);
  collectRefs(schema, doc, visited);
  const s = n.schema;
  if (s.type === "array" && s.items) return objectProperties(doc, s.items, visited);
  if (s.additionalProperties && typeof s.additionalProperties === "object" && !s.properties)
    return objectProperties(doc, s.additionalProperties, visited);
  if (!s.properties || Object.keys(s.properties).length === 0) return null;
  return { props: s.properties, required: s.required ?? [], seen: visited };
}

function collectRefs(schema: SchemaObject | undefined, doc: OpenApiDoc, into: Set<string>): void {
  let cur = schema;
  for (let i = 0; i < 16 && cur; i++) {
    if (cur.$ref) {
      into.add(cur.$ref);
      cur = resolveRef(doc, cur.$ref);
      continue;
    }
    const variants = (cur.anyOf ?? cur.oneOf)?.filter((v) => v.type !== "null");
    cur = variants && variants.length === 1 ? variants[0] : undefined;
  }
}

/** Rows for a schema's fields. Nested objects carry a handle the UI expands on demand. */
export function fieldRows(doc: OpenApiDoc, schema: SchemaObject | undefined, seen: ReadonlySet<string> = new Set()): FieldRow[] {
  const obj = objectProperties(doc, schema, seen);
  if (!obj) return [];
  return Object.entries(obj.props).map(([name, prop]) => {
    const n = normalizeSchema(doc, prop, obj.seen);
    const hasChildren = !n.cyclic && objectProperties(doc, prop, obj.seen) !== null;
    return {
      name,
      type: typeLabel(doc, prop, obj.seen),
      required: obj.required.includes(name),
      description: n.schema.description ?? prop.description,
      defaultValue: n.schema.default !== undefined ? JSON.stringify(n.schema.default) : undefined,
      nested: hasChildren ? { schema: prop, seen: obj.seen } : undefined,
    };
  });
}

// ---------------------------------------------------------------------------
// Example values
// ---------------------------------------------------------------------------

const EXAMPLE_STRINGS: Record<string, string> = {
  model: "lfm2.5-350m",
  deployment: "lfm2.5-350m",
  model_profile: "nuextract3",
  text: "Contact Jane Doe at jane.doe@example.com or +33 6 12 34 56 78.",
  query: "What is the invoice total?",
  question: "What is the invoice total?",
  language: "en",
  schema_name: "invoice",
  name: "invoice-intake",
};

// Bodies whose schema is open-ended (OpenAI-compatible, extra fields allowed).
const EXAMPLE_BODIES: Record<string, JsonValue> = {
  "POST /v1/chat/completions": {
    model: "lfm2.5-350m",
    messages: [{ role: "user", content: "Summarize this clause in one sentence." }],
  },
  "POST /v1/agents/chat/completions": {
    model: "my-agent",
    messages: [{ role: "user", content: "Hello" }],
  },
  "POST /v1/agents/{}/chat/completions": {
    messages: [{ role: "user", content: "Hello" }],
  },
  "POST /v1/embeddings": { model: "lfm2.5-350m", input: ["first passage", "second passage"] },
  "POST /v1/studio/extract": {
    text: "Invoice INV-42, total 120.50 EUR, due 2026-01-31.",
    schema_name: "invoice",
    deployment: "nuextract3",
  },
};

export function exampleValue(
  doc: OpenApiDoc,
  schema: SchemaObject | undefined,
  name = "",
  seen: ReadonlySet<string> = new Set(),
  depth = 0,
): JsonValue {
  const n = normalizeSchema(doc, schema, seen);
  const s = n.schema;
  if (s.example !== undefined) return s.example;
  if (s.examples && s.examples.length > 0) return s.examples[0];
  if (s.default !== undefined && s.default !== null) return s.default;
  if (s.enum && s.enum.length > 0) return s.enum[0];
  if (s.const !== undefined) return s.const;
  if (n.cyclic || depth > 4) return n.schema.type === "array" ? [] : {};
  const visited = new Set(seen);
  collectRefs(schema, doc, visited);
  const type = Array.isArray(s.type) ? s.type[0] : s.type;
  if (type === "array") return [exampleValue(doc, s.items, singular(name), visited, depth + 1)];
  if (type === "object" || s.properties) {
    const out: Record<string, JsonValue> = {};
    const required = new Set(s.required ?? []);
    const entries = Object.entries(s.properties ?? {});
    // Required fields always; optional ones only while the object stays small
    // (or the first few, when nothing is required).
    entries.forEach(([key, prop], i) => {
      if (required.has(key) || entries.length <= 6 || (required.size === 0 && i < 3))
        out[key] = exampleValue(doc, prop, key, visited, depth + 1);
    });
    return out;
  }
  if (type === "integer") return 1;
  if (type === "number") return 1.0;
  if (type === "boolean") return false;
  if (type === "string") {
    if (s.format === "date-time") return "2026-01-01T00:00:00Z";
    if (s.format === "date") return "2026-01-01";
    return EXAMPLE_STRINGS[name] ?? "string";
  }
  return null;
}

function singular(name: string): string {
  return name.endsWith("s") ? name.slice(0, -1) : name;
}

export function normalizedKey(op: Pick<ApiOperation, "method" | "path">): string {
  return `${op.method} ${op.path.replace(/\{[^}]+\}/g, "{}")}`;
}

/** Example JSON body for an operation, or null when it takes none (or takes multipart). */
export function exampleBody(doc: OpenApiDoc, op: ApiOperation): JsonValue | null {
  if (!op.bodyType || op.bodyType.startsWith("multipart/")) return null;
  const preset = EXAMPLE_BODIES[normalizedKey(op)];
  if (preset !== undefined) return preset;
  return exampleValue(doc, op.bodySchema);
}

export interface FormFieldSpec {
  name: string;
  required: boolean;
  file: boolean;
  multiple: boolean;
  type: string;
}

/** Fields of a multipart/form body (file inputs flagged). */
export function formFields(doc: OpenApiDoc, op: ApiOperation): FormFieldSpec[] {
  if (!op.bodyType || !(op.bodyType.startsWith("multipart/") || op.bodyType === "application/x-www-form-urlencoded")) return [];
  const s = normalizeSchema(doc, op.bodySchema).schema;
  const required = new Set(s.required ?? []);
  return Object.entries(s.properties ?? {}).map(([name, prop]) => {
    const p = normalizeSchema(doc, prop).schema;
    const item = p.type === "array" && p.items ? normalizeSchema(doc, p.items).schema : null;
    const file = isFileSchema(p) || (item !== null && isFileSchema(item));
    return { name, required: required.has(name), file, multiple: item !== null && file, type: typeLabel(doc, prop) };
  });
}

// ---------------------------------------------------------------------------
// Snippets
// ---------------------------------------------------------------------------

export interface SnippetInput {
  op: ApiOperation;
  baseUrl: string;
  pathParams: Record<string, string>;
  query: Record<string, string>;
  /** Parsed JSON body (JSON operations). */
  body: JsonValue | null;
  /** Non-file form values (multipart operations); file fields are named in `files`. */
  form: Record<string, string>;
  files: string[];
}

interface SdkCall {
  /** Callable expression on the client, e.g. `client.security.detect_pii`. */
  call: string;
  /** How the request maps onto the call. */
  input: "none" | "body" | "query" | "file";
  /** Keyword arguments the method accepts; omitted when it takes `**kwargs`. */
  args?: string[];
}

// Hand-curated: only calls whose arguments mirror the wire format.
const PY_SDK: Record<string, SdkCall> = {
  "POST /v1/chat/completions": { call: "client.chat.completions.create", input: "body" },
  "POST /v1/embeddings": { call: "client.embeddings.create", input: "body" },
  "POST /v1/rerank": { call: "client.rerank", input: "body" },
  "GET /v1/documents/parse/strategies": { call: "client.documents.parse_strategies", input: "none" },
  "POST /v1/documents/parse": {
    call: "client.documents.parse",
    input: "file",
    args: ["strategy", "filename", "pages", "language"],
  },
  "GET /v1/documents/chunk/strategies": { call: "client.documents.chunk_strategies", input: "none" },
  "POST /v1/documents/chunk": {
    call: "client.documents.chunk",
    input: "body",
    args: ["text", "markdown", "pages", "strategy", "params"],
  },
  "GET /v1/documents/embed/models": { call: "client.documents.embed_models", input: "none" },
  "POST /v1/security/pii/detect": {
    call: "client.security.detect_pii",
    input: "body",
    args: ["text", "entity_types", "analyzers", "model", "min_score"],
  },
  "POST /v1/security/deanonymize": { call: "client.security.deanonymize", input: "body", args: ["text", "vault_token"] },
  "POST /v1/security/guardrails/check": {
    call: "client.security.check_guardrails",
    input: "body",
    args: ["text", "checks", "model", "thresholds", "denylist"],
  },
  "GET /v1/security/audit": {
    call: "client.security.audit",
    input: "query",
    args: ["action", "verdict", "since", "until", "key", "cursor", "limit"],
  },
  "GET /v1/workflows": { call: "client.workflows.list", input: "none" },
  "GET /v1/workflows/{}": { call: "client.workflows.get", input: "none" },
  "POST /v1/workflows/{}/runs": { call: "client.workflows.run", input: "body", args: ["input", "spec"] },
  "GET /v1/workflows/runs": { call: "client.workflows.runs", input: "query", args: ["workflow", "status", "limit"] },
  "GET /v1/workflows/runs/{}": { call: "client.workflows.get_run", input: "none" },
  "POST /v1/workflows/runs/{}/cancel": { call: "client.workflows.cancel_run", input: "none" },
  "GET /v1/workflows/schedules": { call: "client.workflows.schedules.list", input: "none" },
  "GET /v1/workflows/schedules/{}": { call: "client.workflows.schedules.get", input: "none" },
  "POST /v1/workflows/schedules/{}/trigger": { call: "client.workflows.schedules.trigger", input: "none" },
};

const TS_SDK: Record<string, SdkCall> = {
  "POST /v1/chat/completions": { call: "adbi.chat.completions.create", input: "body" },
  "POST /v1/embeddings": { call: "adbi.embeddings.create", input: "body" },
  "POST /v1/rerank": { call: "adbi.rerank", input: "body" },
  "GET /v1/documents/parse/strategies": { call: "adbi.documents.parseStrategies", input: "none" },
  "POST /v1/documents/parse": { call: "adbi.documents.parse", input: "file" },
  "GET /v1/documents/chunk/strategies": { call: "adbi.documents.chunkStrategies", input: "none" },
  "POST /v1/documents/chunk": { call: "adbi.documents.chunk", input: "body" },
  "GET /v1/documents/embed/models": { call: "adbi.documents.embedModels", input: "none" },
  "POST /v1/security/pii/detect": { call: "adbi.security.detectPii", input: "body" },
  "GET /v1/security/pii/entities": { call: "adbi.security.piiEntities", input: "none" },
  "POST /v1/security/anonymize": { call: "adbi.security.anonymize", input: "body" },
  "POST /v1/security/deanonymize": { call: "adbi.security.deanonymize", input: "body" },
  "POST /v1/security/guardrails/check": { call: "adbi.security.checkGuardrails", input: "body" },
  "GET /v1/security/audit": { call: "adbi.security.audit", input: "query" },
  "GET /v1/workflows": { call: "adbi.workflows.list", input: "none" },
  "GET /v1/workflows/{}": { call: "adbi.workflows.get", input: "none" },
  "POST /v1/workflows/{}/runs": { call: "adbi.workflows.run", input: "body" },
  "GET /v1/workflows/runs": { call: "adbi.workflows.runs", input: "query" },
  "GET /v1/workflows/runs/{}": { call: "adbi.workflows.getRun", input: "none" },
  "POST /v1/workflows/runs/{}/cancel": { call: "adbi.workflows.cancelRun", input: "none" },
  "GET /v1/workflows/schedules": { call: "adbi.schedules.list", input: "none" },
  "GET /v1/workflows/schedules/{}": { call: "adbi.schedules.get", input: "none" },
  "POST /v1/workflows/schedules/{}/trigger": { call: "adbi.schedules.trigger", input: "none" },
};

function sdkKeys(input: SnippetInput, sdk: SdkCall): string[] {
  if (sdk.input === "body")
    return input.body && typeof input.body === "object" && !Array.isArray(input.body) ? Object.keys(input.body) : [];
  if (sdk.input === "query") return Object.keys(nonEmpty(input.query));
  if (sdk.input === "file") return Object.keys(nonEmpty(input.form));
  return [];
}

/** The SDK call for this request, or null when the endpoint (or this body) doesn't map onto one. */
function sdkFor(input: SnippetInput, lang: "python" | "typescript"): SdkCall | null {
  const sdk = (lang === "python" ? PY_SDK : TS_SDK)[normalizedKey(input.op)];
  if (!sdk) return null;
  if (sdk.args && sdkKeys(input, sdk).some((k) => !sdk.args!.includes(k))) return null;
  return sdk;
}

export function hasSdk(input: SnippetInput, lang: "python" | "typescript"): boolean {
  return sdkFor(input, lang) !== null;
}

const PLACEHOLDER_FILE = "document.pdf";

function pathParamNames(path: string): string[] {
  return [...path.matchAll(/\{([^}]+)\}/g)].map((m) => m[1]);
}

export function fillPath(path: string, values: Record<string, string>): string {
  return path.replace(/\{([^}]+)\}/g, (_, name: string) => {
    const v = values[name];
    return v ? encodeURIComponent(v) : `{${name}}`;
  });
}

function isArraySchema(s: SchemaObject | undefined): boolean {
  if (!s) return false;
  return s.type === "array" || Boolean((s.anyOf ?? s.oneOf)?.some((v) => v.type === "array"));
}

/** Query values with array parameters split ("a, b" or `["a","b"]`) so they repeat on the wire. */
export function queryValues(op: ApiOperation, query: Record<string, string>): Record<string, string | string[]> {
  const arrays = new Set(op.parameters.filter((p) => p.in === "query" && isArraySchema(p.schema)).map((p) => p.name));
  const out: Record<string, string | string[]> = {};
  for (const [k, v] of Object.entries(nonEmpty(query))) {
    if (!arrays.has(k)) {
      out[k] = v;
      continue;
    }
    let items: unknown = null;
    if (v.trim().startsWith("[")) {
      try {
        items = JSON.parse(v);
      } catch {
        items = null;
      }
    }
    out[k] = (Array.isArray(items) ? items.map(String) : v.split(",")).map((x) => x.trim()).filter(Boolean);
  }
  return out;
}

function queryString(op: ApiOperation, query: Record<string, string>): string {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(queryValues(op, query))) for (const item of [v].flat()) params.append(k, item);
  const s = params.toString();
  return s ? `?${s}` : "";
}

function shellQuote(s: string): string {
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

export function curlSnippet(input: SnippetInput): string {
  const { op } = input;
  const url = `${input.baseUrl}${fillPath(op.path, input.pathParams)}${queryString(op, input.query)}`;
  const lines = [`curl -X ${op.method} ${shellQuote(url)}`, `  -H "X-API-Key: $ADBI_API_KEY"`];
  if (op.bodyType?.startsWith("multipart/")) {
    for (const f of input.files) lines.push(`  -F ${shellQuote(`${f}=@${PLACEHOLDER_FILE}`)}`);
    for (const [k, v] of Object.entries(input.form)) if (v !== "") lines.push(`  -F ${shellQuote(`${k}=${v}`)}`);
  } else if (op.bodyType && input.body !== null) {
    lines.push(`  -H "Content-Type: application/json"`);
    lines.push(`  -d ${shellQuote(JSON.stringify(input.body, null, 2))}`);
  }
  return lines.join(" \\\n");
}

/** JSON value as a Python literal (True/False/None), indented like `json.dumps(indent=4)`. */
export function pyLiteral(value: JsonValue, indent = 0): string {
  const pad = " ".repeat(indent + 4);
  const end = " ".repeat(indent);
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "number") return String(value);
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    return `[\n${value.map((v) => pad + pyLiteral(v, indent + 4)).join(",\n")},\n${end}]`;
  }
  const entries = Object.entries(value);
  if (entries.length === 0) return "{}";
  return `{\n${entries.map(([k, v]) => `${pad}${JSON.stringify(k)}: ${pyLiteral(v, indent + 4)}`).join(",\n")},\n${end}}`;
}

const PY_IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
const PY_KEYWORDS = new Set(["from", "class", "def", "return", "global", "lambda", "import", "pass", "in", "is", "not", "and", "or", "if", "else", "for", "while", "with", "as", "try", "except", "raise", "del", "yield", "None", "True", "False"]);

function pyKwargs(values: Record<string, JsonValue>, indent: number): string[] {
  return Object.entries(values).map(([k, v]) =>
    PY_IDENT.test(k) && !PY_KEYWORDS.has(k) ? `${k}=${pyLiteral(v, indent)}` : `**{${JSON.stringify(k)}: ${pyLiteral(v, indent)}}`,
  );
}

function pyCall(call: string, args: string[]): string {
  if (args.length === 0) return `${call}()`;
  return `${call}(\n${args.map((a) => `    ${a}`).join(",\n")},\n)`;
}

export function pythonSnippet(input: SnippetInput): string {
  const { op } = input;
  const sdk = sdkFor(input, "python");
  if (sdk) {
    const args = pathParamNames(op.path).map((n) => JSON.stringify(input.pathParams[n] || n));
    if (sdk.input === "body" && input.body && typeof input.body === "object" && !Array.isArray(input.body))
      args.push(...pyKwargs(input.body, 4));
    if (sdk.input === "query") {
      const typed = Object.fromEntries(
        Object.entries(queryValues(op, input.query)).map(([k, v]) => [
          k,
          typeof v === "string" && /^-?\d+(\.\d+)?$/.test(v) ? Number(v) : v,
        ]),
      );
      args.push(...pyKwargs(typed, 4));
    }
    if (sdk.input === "file") {
      args.push(`open(${JSON.stringify(PLACEHOLDER_FILE)}, "rb")`);
      args.push(...pyKwargs(nonEmpty(input.form), 4));
    }
    return [
      "import os",
      "",
      "from adbi_platform import Client",
      "",
      `client = Client(${JSON.stringify(input.baseUrl)}, api_key=os.environ["ADBI_API_KEY"])`,
      "",
      `result = ${pyCall(sdk.call, args)}`,
      "print(result)",
    ].join("\n");
  }
  const url = `${input.baseUrl}${fillPath(op.path, input.pathParams)}`;
  const args = [JSON.stringify(url), `headers={"X-API-Key": os.environ["ADBI_API_KEY"]}`];
  const q = queryValues(op, input.query);
  if (Object.keys(q).length > 0) args.push(`params=${pyLiteral(q, 4)}`);
  if (op.bodyType?.startsWith("multipart/")) {
    if (input.files.length > 0)
      args.push(`files={${input.files.map((f) => `${JSON.stringify(f)}: open(${JSON.stringify(PLACEHOLDER_FILE)}, "rb")`).join(", ")}}`);
    const form = nonEmpty(input.form);
    if (Object.keys(form).length > 0) args.push(`data=${pyLiteral(form, 4)}`);
  } else if (op.bodyType && input.body !== null) {
    args.push(`json=${pyLiteral(input.body, 4)}`);
  }
  args.push("timeout=60");
  return [
    "import os",
    "",
    "import httpx",
    "",
    `response = ${pyCall(`httpx.${op.method === "GET" ? "get" : op.method.toLowerCase()}`, args)}`,
    "response.raise_for_status()",
    'if response.headers.get("content-type", "").startswith("application/json"):',
    "    print(response.json())",
    "else:",
    "    print(response.text)",
  ].join("\n");
}

function tsLiteral(value: JsonValue): string {
  return JSON.stringify(value, null, 2);
}

export function typescriptSnippet(input: SnippetInput): string {
  const { op } = input;
  const sdk = sdkFor(input, "typescript");
  if (sdk) {
    const args = pathParamNames(op.path).map((n) => JSON.stringify(input.pathParams[n] || n));
    const lines = ['import { AdbiClient } from "@adbi/platform";'];
    if (sdk.input === "file") lines.push('import { openAsBlob } from "node:fs";');
    lines.push("", `const adbi = new AdbiClient({ baseUrl: ${JSON.stringify(input.baseUrl)}, apiKey: process.env.ADBI_API_KEY });`, "");
    if (sdk.input === "body" && input.body !== null) args.push(tsLiteral(input.body));
    const q = queryValues(op, input.query);
    if (sdk.input === "query" && Object.keys(q).length > 0) args.push(tsLiteral(q));
    if (sdk.input === "file") {
      lines.push(`const file = await openAsBlob(${JSON.stringify(PLACEHOLDER_FILE)});`);
      args.unshift("file");
      const form = nonEmpty(input.form);
      if (Object.keys(form).length > 0) args.push(tsLiteral(form));
    }
    lines.push(`const result = await ${sdk.call}(${args.join(", ")});`, "console.log(result);");
    return lines.join("\n");
  }
  const url = `${input.baseUrl}${fillPath(op.path, input.pathParams)}${queryString(op, input.query)}`;
  const lines: string[] = [];
  const init = [`  method: ${JSON.stringify(op.method)},`];
  if (op.bodyType?.startsWith("multipart/")) {
    lines.push('import { openAsBlob } from "node:fs";', "", "const form = new FormData();");
    for (const f of input.files) lines.push(`form.append(${JSON.stringify(f)}, await openAsBlob(${JSON.stringify(PLACEHOLDER_FILE)}), ${JSON.stringify(PLACEHOLDER_FILE)});`);
    for (const [k, v] of Object.entries(nonEmpty(input.form))) lines.push(`form.append(${JSON.stringify(k)}, ${JSON.stringify(v)});`);
    lines.push("");
    init.push('  headers: { "X-API-Key": process.env.ADBI_API_KEY ?? "" },', "  body: form,");
  } else if (op.bodyType && input.body !== null) {
    init.push(
      '  headers: { "X-API-Key": process.env.ADBI_API_KEY ?? "", "Content-Type": "application/json" },',
      `  body: JSON.stringify(${tsLiteral(input.body).replace(/\n/g, "\n  ")}),`,
    );
  } else {
    init.push('  headers: { "X-API-Key": process.env.ADBI_API_KEY ?? "" },');
  }
  lines.push(
    `const response = await fetch(${JSON.stringify(url)}, {`,
    ...init,
    "});",
    "if (!response.ok) throw new Error(`HTTP ${response.status}: ${await response.text()}`);",
    'const contentType = response.headers.get("content-type") ?? "";',
    'console.log(contentType.includes("application/json") ? await response.json() : await response.text());',
  );
  return lines.join("\n");
}

function nonEmpty(values: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(values).filter(([, v]) => v !== ""));
}

// ---------------------------------------------------------------------------
// Try it
// ---------------------------------------------------------------------------

export interface TryInputs {
  pathParams: Record<string, string>;
  query: Record<string, string>;
  /** Raw JSON text from the editor (JSON operations). */
  bodyText: string;
  form: Record<string, string>;
  files: Record<string, File[]>;
}

export class TryRequestError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TryRequestError";
  }
}

/** Assemble the fetch call for "Try it". Throws TryRequestError on missing params or invalid JSON. */
export function buildTryRequest(
  op: ApiOperation,
  inputs: TryInputs,
  baseUrl: string = API_BASE,
  auth: Record<string, string> = authHeader(),
): { url: string; init: RequestInit } {
  for (const p of op.parameters) {
    const v = p.in === "path" ? inputs.pathParams[p.name] : p.in === "query" ? inputs.query[p.name] : undefined;
    if (p.required && (p.in === "path" || p.in === "query") && !v?.trim())
      throw new TryRequestError(`Missing required parameter: ${p.name}`);
  }
  const url = `${baseUrl}${fillPath(op.path, inputs.pathParams)}${queryString(op, inputs.query)}`;
  const headers: Record<string, string> = { Accept: "application/json, text/event-stream", ...auth };
  const init: RequestInit = { method: op.method, headers };
  if (op.bodyType?.startsWith("multipart/") || op.bodyType === "application/x-www-form-urlencoded") {
    const form = new FormData();
    for (const [name, files] of Object.entries(inputs.files)) for (const f of files) form.append(name, f, f.name);
    for (const [k, v] of Object.entries(inputs.form)) if (v !== "") form.append(k, v);
    init.body = form;
  } else if (op.bodyType) {
    const text = inputs.bodyText.trim();
    if (text) {
      try {
        JSON.parse(text);
      } catch (e) {
        throw new TryRequestError(`Request body is not valid JSON: ${e instanceof Error ? e.message : String(e)}`);
      }
      headers["Content-Type"] = "application/json";
      init.body = text;
    } else if (op.bodyRequired) {
      throw new TryRequestError("This operation needs a request body");
    }
  }
  return { url, init };
}

export interface TryResult {
  status: number;
  statusText: string;
  latencyMs: number;
  contentType: string;
  streaming: boolean;
  text: string;
}

/** Send the request; SSE bodies are reported chunk by chunk through `onProgress`. */
export async function sendTryRequest(
  req: { url: string; init: RequestInit },
  onProgress?: (partial: TryResult) => void,
  signal?: AbortSignal,
): Promise<TryResult> {
  const started = performance.now();
  const res = await fetch(req.url, { ...req.init, signal });
  const contentType = res.headers.get("content-type") ?? "";
  const streaming = contentType.includes("text/event-stream");
  const result: TryResult = {
    status: res.status,
    statusText: res.statusText,
    latencyMs: Math.round(performance.now() - started),
    contentType,
    streaming,
    text: "",
  };
  if (streaming && res.body) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      result.text += decoder.decode(value, { stream: true });
      onProgress?.({ ...result });
    }
    result.text += decoder.decode();
  } else {
    result.text = await res.text();
  }
  result.latencyMs = Math.round(performance.now() - started);
  return result;
}

/** Pretty-print a JSON response body; anything else is returned unchanged. */
export function prettyBody(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}
