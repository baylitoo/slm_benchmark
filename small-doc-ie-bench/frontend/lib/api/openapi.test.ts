import { describe, expect, it } from "vitest";
import {
  buildTryRequest,
  curlSnippet,
  exampleBody,
  fieldRows,
  formFields,
  groupByProduct,
  hasSdk,
  listOperations,
  pythonSnippet,
  sendTryRequest,
  typeLabel,
  typescriptSnippet,
  TryRequestError,
  type ApiOperation,
  type OpenApiDoc,
  type SnippetInput,
  type TryInputs,
} from "./openapi";

const authParams = [
  { name: "x-api-key", in: "header", schema: { anyOf: [{ type: "string" }, { type: "null" }] } },
  { name: "authorization", in: "header", schema: { anyOf: [{ type: "string" }, { type: "null" }] } },
];

const DOC = {
  openapi: "3.1.0",
  paths: {
    "/v1/security/pii/detect": {
      post: {
        tags: ["AI Security"],
        summary: "Detect PII",
        parameters: [authParams[0]],
        requestBody: {
          required: true,
          content: { "application/json": { schema: { $ref: "#/components/schemas/PiiDetectRequest" } } },
        },
        responses: {
          "200": {
            description: "Successful Response",
            content: { "application/json": { schema: { $ref: "#/components/schemas/PiiDetection" } } },
          },
          "422": { description: "Validation Error" },
        },
      },
    },
    "/v1/documents/parse": {
      post: {
        tags: ["Document Intelligence"],
        summary: "Parse",
        requestBody: {
          required: true,
          content: { "multipart/form-data": { schema: { $ref: "#/components/schemas/Body_parse" } } },
        },
        responses: { "200": { description: "OK" } },
      },
    },
    "/v1/workflows/{name}/runs": {
      post: {
        tags: ["Workflows"],
        summary: "Start run",
        parameters: [{ name: "name", in: "path", required: true, schema: { type: "string" } }],
        requestBody: { content: { "application/json": { schema: { type: "object", properties: { input: { type: "object" } } } } } },
        responses: { "202": { description: "Accepted" } },
      },
    },
    "/v1/chat/completions": {
      post: {
        tags: ["chat"],
        summary: "Chat Completions",
        parameters: authParams,
        requestBody: { required: true, content: { "application/json": { schema: { type: "object" } } } },
        responses: { "200": { description: "OK", content: { "application/json": { schema: { title: "Response" } } } } },
      },
    },
    "/v1/platform/products": { get: { tags: ["Platform"], summary: "Products", responses: {} } },
    "/v1/inference/savings": { get: { tags: ["Inference"], summary: "Savings", responses: {} } },
    "/healthz": { get: { summary: "Healthz", responses: {} } },
    "/v1/extract/text": { post: { summary: "Extract Text", responses: {} } },
    "/v1/experiments": { get: { summary: "Query Experiments", responses: {} } },
    "/v1/nodes": {
      get: {
        tags: ["serving"],
        summary: "List nodes",
        parameters: [{ name: "limit", in: "query", schema: { type: "integer" } }],
        responses: {},
      },
    },
  },
  components: {
    schemas: {
      PiiDetectRequest: {
        type: "object",
        required: ["text"],
        properties: {
          text: { type: "string", description: "Text to scan" },
          entity_types: { anyOf: [{ type: "array", items: { type: "string" } }, { type: "null" }] },
          options: { $ref: "#/components/schemas/Options" },
        },
      },
      Options: {
        type: "object",
        properties: { min_score: { type: "number", default: 0.5 }, mode: { enum: ["fast", "accurate"] } },
      },
      PiiDetection: {
        type: "object",
        properties: { entities: { type: "array", items: { $ref: "#/components/schemas/Entity" } } },
      },
      // Self-referential: an entity may contain child entities.
      Entity: {
        type: "object",
        properties: {
          label: { type: "string" },
          children: { anyOf: [{ type: "array", items: { $ref: "#/components/schemas/Entity" } }, { type: "null" }] },
        },
      },
      Body_parse: {
        type: "object",
        required: ["file"],
        properties: {
          file: { type: "string", contentMediaType: "application/octet-stream" },
          strategy: { anyOf: [{ type: "string" }, { type: "null" }] },
        },
      },
    },
  },
} as unknown as OpenApiDoc;

const ops = listOperations(DOC);
const op = (id: string): ApiOperation => {
  const found = ops.find((o) => o.id === id);
  if (!found) throw new Error(`missing ${id}`);
  return found;
};

function snippetInput(o: ApiOperation, extra: Partial<SnippetInput> = {}): SnippetInput {
  return {
    op: o,
    baseUrl: "https://adbi.example.com",
    pathParams: {},
    query: {},
    body: exampleBody(DOC, o),
    form: {},
    files: formFields(DOC, o).filter((f) => f.file).map((f) => f.name),
    ...extra,
  };
}

const emptyInputs: TryInputs = { pathParams: {}, query: {}, bodyText: "", form: {}, files: {} };

describe("grouping", () => {
  it("groups by product tag, then legacy tag, then path prefix, in a fixed order; the rest is Core", () => {
    const groups = groupByProduct(ops);
    expect(groups.map((g) => g.product)).toEqual([
      "Inference",
      "Document Intelligence",
      "AI Security",
      "Workflows",
      "Platform",
      "Core",
    ]);
    const inference = groups.find((g) => g.product === "Inference")!;
    expect(inference.sections.map((s) => s.tag)).toEqual(["", "chat", "serving"]);
    expect(op("POST /v1/extract/text").product).toBe("Document Intelligence");
    const core = groups.find((g) => g.product === "Core")!;
    expect(core.sections.flatMap((s) => s.operations.map((o) => o.path))).toEqual(["/healthz", "/v1/experiments"]);
  });

  it("strips credential headers from parameters and notes Bearer support", () => {
    const chat = op("POST /v1/chat/completions");
    expect(chat.parameters).toEqual([]);
    expect(chat.acceptsBearer).toBe(true);
    expect(op("POST /v1/security/pii/detect").acceptsBearer).toBe(false);
  });
});

describe("$ref resolution", () => {
  it("resolves refs and nullable unions into readable field rows", () => {
    const rows = fieldRows(DOC, op("POST /v1/security/pii/detect").bodySchema);
    expect(rows.map((r) => [r.name, r.type, r.required])).toEqual([
      ["text", "string", true],
      ["entity_types", "string[] | null", false],
      ["options", "Options", false],
    ]);
    const options = rows[2].nested!;
    const nested = fieldRows(DOC, options.schema, options.seen);
    expect(nested.map((r) => [r.name, r.type, r.defaultValue])).toEqual([
      ["min_score", "number", "0.5"],
      ["mode", '"fast" | "accurate"', undefined],
    ]);
  });

  it("stops at self-referencing schemas", () => {
    const response = op("POST /v1/security/pii/detect").responses[0].schema;
    expect(typeLabel(DOC, response)).toBe("PiiDetection");
    const [entities] = fieldRows(DOC, response);
    expect(entities.type).toBe("Entity[]");
    const entityRows = fieldRows(DOC, entities.nested!.schema, entities.nested!.seen);
    const children = entityRows.find((r) => r.name === "children")!;
    expect(children.type).toBe("Entity[] | null");
    expect(children.nested).toBeUndefined();
    expect(() => exampleBody(DOC, op("POST /v1/security/pii/detect"))).not.toThrow();
  });
});

describe("snippets", () => {
  it("uses the SDKs where the endpoint maps and never embeds a real key", () => {
    const pii = snippetInput(op("POST /v1/security/pii/detect"), { body: { text: "Jane", entity_types: null } });
    const py = pythonSnippet(pii);
    expect(py).toContain("from adbi_platform import Client");
    expect(py).toContain("client.security.detect_pii(");
    expect(py).toContain('text="Jane"');
    expect(py).toContain("entity_types=None");
    const ts = typescriptSnippet(pii);
    expect(ts).toContain('import { AdbiClient } from "@adbi/platform"');
    expect(ts).toContain("adbi.security.detectPii({");
    const curl = curlSnippet(pii);
    expect(curl).toContain("curl -X POST 'https://adbi.example.com/v1/security/pii/detect'");
    expect(curl).toContain('-H "X-API-Key: $ADBI_API_KEY"');
    expect(curl).toContain('"text": "Jane"');
  });

  it("falls back to httpx when the body has a field the SDK method does not accept", () => {
    const pii = snippetInput(op("POST /v1/security/pii/detect"), { body: { texts: ["a", "b"] } });
    expect(hasSdk(pii, "python")).toBe(false);
    expect(pythonSnippet(pii)).toContain("httpx.post(");
    expect(typescriptSnippet(pii)).toContain("adbi.security.detectPii(");
  });

  it("passes path parameters positionally and falls back to httpx / fetch", () => {
    const run = snippetInput(op("POST /v1/workflows/{name}/runs"), {
      pathParams: { name: "invoice-intake" },
      body: { input: { url: "s3://in/a.pdf" } },
    });
    expect(pythonSnippet(run)).toContain('client.workflows.run(\n    "invoice-intake",\n    input={');
    expect(typescriptSnippet(run)).toContain('adbi.workflows.run("invoice-intake", {');

    const nodes = snippetInput(op("GET /v1/nodes"), { query: { limit: "5" } });
    const py = pythonSnippet(nodes);
    expect(py).toContain("import httpx");
    expect(py).toContain("httpx.get(");
    expect(py).toContain('"limit": "5"');
    expect(typescriptSnippet(nodes)).toContain('await fetch("https://adbi.example.com/v1/nodes?limit=5"');
  });

  it("renders multipart uploads as form fields", () => {
    const parse = snippetInput(op("POST /v1/documents/parse"), { form: { strategy: "rapidocr" } });
    expect(curlSnippet(parse)).toContain("-F 'file=@document.pdf'");
    expect(curlSnippet(parse)).toContain("-F 'strategy=rapidocr'");
    expect(pythonSnippet(parse)).toContain('client.documents.parse(\n    open("document.pdf", "rb"),\n    strategy="rapidocr",');
  });
});

describe("array query parameters and non-JSON responses", () => {
  const [token] = listOperations({
    paths: {
      "/v1/studio/realtime-token": {
        get: {
          parameters: [
            {
              name: "topics",
              in: "query",
              schema: { anyOf: [{ type: "array", items: { type: "string" } }, { type: "null" }] },
            },
          ],
          responses: {},
        },
      },
    },
  } as unknown as OpenApiDoc);

  it("repeats array query parameters in Try it and every snippet", () => {
    const query = { topics: "status, result" };
    const { url } = buildTryRequest(token, { ...emptyInputs, query }, "http://api", {});
    expect(url).toBe("http://api/v1/studio/realtime-token?topics=status&topics=result");
    const json = buildTryRequest(token, { ...emptyInputs, query: { topics: '["status","result"]' } }, "http://api", {});
    expect(json.url).toBe(url);
    const input = { ...snippetInput(token), body: null, query };
    expect(curlSnippet(input)).toContain("?topics=status&topics=result");
    expect(typescriptSnippet(input)).toContain("?topics=status&topics=result");
    expect(pythonSnippet(input)).toContain('"topics": [\n            "status",\n            "result",\n        ],');
  });

  it("prints non-JSON responses as text in the fallback snippets", () => {
    const input = { ...snippetInput(token), body: null };
    expect(pythonSnippet(input)).toContain("print(response.text)");
    expect(typescriptSnippet(input)).toContain("await response.text()");
  });
});

describe("try it", () => {
  it("builds a JSON request with the stored credential", () => {
    const pii = op("POST /v1/security/pii/detect");
    const { url, init } = buildTryRequest(pii, { ...emptyInputs, bodyText: '{"text": "Jane"}' }, "http://api", {
      "X-API-Key": "sk-test",
    });
    expect(url).toBe("http://api/v1/security/pii/detect");
    expect(init.method).toBe("POST");
    expect(init.body).toBe('{"text": "Jane"}');
    expect(init.headers).toMatchObject({ "X-API-Key": "sk-test", "Content-Type": "application/json" });
  });

  it("encodes path and query params, rejects bad JSON and missing path params", () => {
    const run = op("POST /v1/workflows/{name}/runs");
    expect(() => buildTryRequest(run, emptyInputs, "http://api", {})).toThrow(TryRequestError);
    expect(() =>
      buildTryRequest(run, { ...emptyInputs, pathParams: { name: "a b" }, bodyText: "{oops" }, "http://api", {}),
    ).toThrow(/not valid JSON/);
    const { url } = buildTryRequest(op("GET /v1/nodes"), { ...emptyInputs, query: { limit: "5" } }, "http://api", {});
    expect(url).toBe("http://api/v1/nodes?limit=5");
    const started = buildTryRequest(run, { ...emptyInputs, pathParams: { name: "a b" } }, "http://api", {});
    expect(started.url).toBe("http://api/v1/workflows/a%20b/runs");
  });

  it("sends multipart as FormData without forcing a content type", () => {
    const file = new File(["%PDF"], "scan.pdf", { type: "application/pdf" });
    const { init } = buildTryRequest(
      op("POST /v1/documents/parse"),
      { ...emptyInputs, files: { file: [file] }, form: { strategy: "rapidocr", language: "" } },
      "http://api",
      {},
    );
    expect(init.body).toBeInstanceOf(FormData);
    const form = init.body as FormData;
    expect((form.get("file") as File).name).toBe("scan.pdf");
    expect(form.get("strategy")).toBe("rapidocr");
    expect(form.has("language")).toBe(false);
    expect(init.headers).not.toHaveProperty("Content-Type");
  });

  it("reports server-sent events as they arrive", async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"delta":"Hel"}\n\n'));
        controller.enqueue(encoder.encode('data: {"delta":"lo"}\n\n'));
        controller.close();
      },
    });
    const original = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } })) as typeof fetch;
    try {
      const partials: string[] = [];
      const result = await sendTryRequest({ url: "http://api/x", init: {} }, (p) => partials.push(p.text));
      expect(result.streaming).toBe(true);
      expect(partials.length).toBeGreaterThanOrEqual(1);
      expect(result.text).toBe('data: {"delta":"Hel"}\n\ndata: {"delta":"lo"}\n\n');
    } finally {
      globalThis.fetch = original;
    }
  });
});
