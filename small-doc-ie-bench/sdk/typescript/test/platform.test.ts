import { describe, expect, it } from "vitest";

import { AdbiError } from "../src/index.js";
import { bodyJson, json, mockClient } from "./helpers.js";

describe("documents", () => {
  it("parses a file as multipart with the strategy, pages and formats fields", async () => {
    const parsed = {
      strategy: "rapidocr",
      backend_version: "3.4",
      page_count: 1,
      pages: [{ page: 1, text: "Invoice", blocks: [] }],
      text: "Invoice",
      latency_ms: 120,
      cache_hit: false,
      quality: {},
    };
    const { client, calls } = mockClient(() => json(parsed));
    const file = new File([new Uint8Array([1, 2, 3])], "scan.png", { type: "image/png" });

    const result = await client.documents.parse(file, { strategy: "rapidocr", pages: "1-2", formats: ["text", "blocks"] });

    expect(result.page_count).toBe(1);
    const form = calls[0]!.body as FormData;
    expect(calls[0]!.url.pathname).toBe("/v1/documents/parse");
    expect((form.get("file") as File).name).toBe("scan.png");
    expect(form.get("strategy")).toBe("rapidocr");
    expect(form.get("pages")).toBe("1-2");
    expect(form.get("formats")).toBe("text,blocks");
    expect(form.has("language")).toBe(false);
    expect(calls[0]!.headers.get("Content-Type")).toBeNull();
  });

  it("embeds a file as a nested base64 object", async () => {
    const { client, calls } = mockClient(() =>
      json({ model: "jina-clip-v2", modality: "document", strategy: "page_images", dimensions: 128, items: [], latency_ms: 40, truncated: false }),
    );
    await client.documents.embed({ model: "jina-clip-v2", mode: "pages", file: new Uint8Array([37, 80, 68, 70]), filename: "a.pdf" });
    expect(bodyJson(calls[0]!)).toEqual({ model: "jina-clip-v2", mode: "pages", file: { filename: "a.pdf", content_b64: "JVBERg==" } });
  });

  it("chunk requires exactly one source", () => {
    const { client } = mockClient(() => json({}));
    expect(() => client.documents.chunk({ text: "a", markdown: "# a" })).toThrow(AdbiError);
  });
});

describe("security", () => {
  it("sends audit filters as query params, skipping unset ones", async () => {
    const { client, calls } = mockClient(() => json({ events: [], next_cursor: null, total: 0 }));
    await client.security.audit({ action: "pii_detect", cursor: 120, limit: 50 });
    const url = calls[0]!.url;
    expect(url.pathname).toBe("/v1/security/audit");
    expect(Object.fromEntries(url.searchParams)).toEqual({ action: "pii_detect", cursor: "120", limit: "50" });
  });

  it("detectPii requires exactly one of text or texts", () => {
    const { client } = mockClient(() => json({}));
    expect(() => client.security.detectPii({})).toThrow(/exactly one of 'text' or 'texts'/);
  });
});

describe("workflows", () => {
  it("wait polls a run until it reaches a terminal status", async () => {
    const statuses = ["queued", "running", "succeeded"];
    const { client, calls } = mockClient((_req, i) =>
      json({
        id: "wfr_1",
        workflow: "invoice-intake",
        status: statuses[i],
        trigger: "api",
        input: {},
        steps: [],
        created_at: "2026-12-14T01:00:00Z",
      }),
    );
    const run = await client.workflows.wait("wfr_1", { pollIntervalMs: 1 });
    expect(run.status).toBe("succeeded");
    expect(calls).toHaveLength(3);
    expect(calls[0]!.url.pathname).toBe("/v1/workflows/runs/wfr_1");
  });

  it("schedules are reachable top-level and under workflows", async () => {
    const { client, calls } = mockClient(() =>
      json({ cron: "0 6 * * 1-5", timezone: "Europe/Paris", description: "weekdays at 06:00", next_fire_times: [] }),
    );
    expect(client.workflows.schedules).toBe(client.schedules);
    await client.schedules.preview({ cron: "0 6 * * 1-5", timezone: "Europe/Paris" });
    expect(calls[0]!.url.pathname).toBe("/v1/workflows/schedules/preview");
    expect(calls[0]!.url.searchParams.get("cron")).toBe("0 6 * * 1-5");
  });
});

describe("collections", () => {
  it("uploads every file under the 'files' field", async () => {
    const doc = { id: 7, filename: "a.pdf", size_bytes: 3, status: "queued", error: null, pages: 0, chunk_count: 0, created_at: null, updated_at: null };
    const { client, calls } = mockClient(() => json([doc, { ...doc, id: 8, filename: "notes.md" }], 202));
    const docs = await client.collections.addDocuments("contracts", [
      new File([new Uint8Array([1])], "a.pdf"),
      { file: new Uint8Array([35]), filename: "notes.md" },
    ]);
    expect(docs.map((d) => d.id)).toEqual([7, 8]);
    expect(calls[0]!.url.pathname).toBe("/v1/documents/collections/contracts/documents");
    const files = (calls[0]!.body as FormData).getAll("files") as File[];
    expect(files.map((f) => f.name)).toEqual(["a.pdf", "notes.md"]);
  });

  it("ask sends the chat model and returns cited sources", async () => {
    const { client, calls } = mockClient(() =>
      json({ answer: "30 days [1].", refused: false, reason: null, citations: [], sources: [], model: "lfm2.5-350m", warnings: [] }),
    );
    const answer = await client.collections.ask("contracts", { question: "Notice period?", model: "lfm2.5-350m", top_k: 4 });
    expect(answer.refused).toBe(false);
    expect(calls[0]!.url.pathname).toBe("/v1/documents/collections/contracts/ask");
    expect(bodyJson(calls[0]!)).toEqual({ question: "Notice period?", model: "lfm2.5-350m", top_k: 4 });
  });
});

describe("templates", () => {
  it("filters by industry and installs under an optional name", async () => {
    const { client, calls } = mockClient((_req, i) =>
      i === 0 ? json([]) : json({ template: "invoice-intake", workflow: { name: "ap-intake", steps: [] }, schemas: [] }, 201),
    );
    await client.templates.list({ industry: "finance" });
    const installed = await client.workflows.templates.install("invoice-intake", { name: "ap-intake" });
    expect(calls[0]!.url.pathname).toBe("/v1/workflows/templates");
    expect(calls[0]!.url.searchParams.get("industry")).toBe("finance");
    expect(calls[1]!.url.pathname).toBe("/v1/workflows/templates/invoice-intake/install");
    expect(bodyJson(calls[1]!)).toEqual({ name: "ap-intake" });
    expect(installed.workflow.name).toBe("ap-intake");
  });
});
