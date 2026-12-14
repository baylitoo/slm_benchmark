import { describe, expect, it } from "vitest";

import {
  AdbiClient,
  APIConnectionError,
  APITimeoutError,
  ConflictError,
  InvalidRequestError,
  ModelLoadingError,
  NotFoundError,
  RateLimitError,
  ServerError,
} from "../src/index.js";
import { bodyJson, extraction, json, mockClient } from "./helpers.js";

describe("transport", () => {
  it("sends the API key and JSON body to the joined URL", async () => {
    const { client, calls } = mockClient(() => json(extraction));
    const result = await client.extract.text("Invoice INV-001", { model_profile: "nuextract3" });

    expect(result.request_id).toBe("req_1");
    const [req] = calls;
    expect(req?.url.href).toBe("https://adbi.test/v1/extract/text");
    expect(req?.headers.get("X-API-Key")).toBe("sk-test");
    expect(req?.headers.get("Content-Type")).toBe("application/json");
    expect(bodyJson(req!)).toEqual({ text: "Invoice INV-001", model_profile: "nuextract3" });
  });

  it("requires a base URL", () => {
    expect(() => new AdbiClient({ fetch: async () => json({}) })).toThrow(/baseUrl is required/);
  });

  it("maps error statuses to typed errors with the server's message", async () => {
    const responses = [
      json({ detail: "workflow 'nightly' does not exist" }, 404),
      json({ detail: [{ loc: ["body", "cron"], msg: "bad cron" }] }, 422),
      json({ error: { message: "too many requests", type: "rate_limit" } }, 429, { "Retry-After": "3" }),
      json({ detail: "schema 'invoice' exists" }, 409),
    ];
    const { client } = mockClient((_req, i) => responses[i]!);

    await expect(client.workflows.get("nightly")).rejects.toThrow(NotFoundError);
    const invalid = await client.schedules
      .create({ name: "n", workflow: "nightly", cron: "nope" })
      .catch((e: unknown) => e);
    expect(invalid).toBeInstanceOf(InvalidRequestError);
    expect((invalid as InvalidRequestError).message).toBe("[422] body.cron: bad cron");
    const limited = await client.chat.completions
      .create({ model: "lfm2.5-350m", messages: [{ role: "user", content: "hi" }] })
      .catch((e: unknown) => e);
    expect(limited).toBeInstanceOf(RateLimitError);
    expect((limited as RateLimitError).retryAfterSeconds).toBe(3);
    await expect(client.workflows.create({ name: "n", steps: [] })).rejects.toBeInstanceOf(ConflictError);
  });

  it("retries idempotent calls on 503 and network failures, but not writes", async () => {
    let n = 0;
    const flaky = mockClient(() => {
      n += 1;
      if (n === 1) throw new TypeError("fetch failed");
      if (n === 2) return json({ detail: "busy" }, 503);
      return json({ verdict: "allow", checks: [], latency_ms: 1.2 });
    });
    const verdict = await flaky.client.security.checkGuardrails({ text: "hello" });
    expect(verdict.verdict).toBe("allow");
    expect(flaky.calls).toHaveLength(3);

    const write = mockClient(() => json({ detail: "busy" }, 503));
    await expect(write.client.security.anonymize({ text: "Jane Doe" })).rejects.toBeInstanceOf(ServerError);
    expect(write.calls).toHaveLength(1);

    const down = mockClient(() => {
      throw new TypeError("fetch failed");
    }, { maxRetries: 1 });
    await expect(down.client.documents.parseStrategies()).rejects.toBeInstanceOf(APIConnectionError);
    expect(down.calls).toHaveLength(2);
  });

  it("raises ModelLoadingError only for a 202 loading payload", async () => {
    const loading = mockClient(() =>
      json({ status: "loading", deployment: "nuextract3", eta_seconds: 42.5, message: "starting" }, 202),
    );
    const error = await loading.client.embeddings
      .create({ model: "nuextract3", input: "x" })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ModelLoadingError);
    expect((error as ModelLoadingError).etaSeconds).toBe(42.5);
    expect((error as ModelLoadingError).deployment).toBe("nuextract3");

    const started = mockClient(() => json({ run_id: "wfr_1", status: "queued", mode: "inline" }, 202));
    const run = await started.client.workflows.run("invoice-intake", { input: { url: "s3://in/a.pdf" } });
    expect(run).toEqual({ run_id: "wfr_1", status: "queued", mode: "inline" });
    expect(bodyJson(started.calls[0]!)).toEqual({ input: { url: "s3://in/a.pdf" } });
  });

  it("returns nothing for an empty 204 body", async () => {
    const { client, calls } = mockClient(() => new Response(null, { status: 204 }));
    await expect(client.schedules.delete("abc123")).resolves.toBeUndefined();
    expect(calls[0]?.method).toBe("DELETE");
    expect(calls[0]?.url.pathname).toBe("/v1/workflows/schedules/abc123");
  });

  it("times out a hung request", async () => {
    const { client } = mockClient(
      (req) =>
        new Promise<Response>((_resolve, reject) => {
          req.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
        }),
      { timeoutMs: 20, maxRetries: 0 },
    );
    await expect(client.workflows.list()).rejects.toBeInstanceOf(APITimeoutError);
  });

  it("saves a schema with overwrite by falling back to PUT on 409", async () => {
    const spec = { document_type: "purchase_order", fields: [{ name: "po_number", type: "string" as const }] };
    const { client, calls } = mockClient((_req, i) =>
      i === 0
        ? json({ detail: "exists" }, 409)
        : json({ name: "purchase_order", spec, created_at: null, updated_at: null }),
    );
    const saved = await client.schemas.save(spec, { overwrite: true });
    expect(saved.name).toBe("purchase_order");
    expect(calls.map((c) => `${c.method} ${c.url.pathname}`)).toEqual([
      "POST /v1/studio/schemas/dynamic",
      "PUT /v1/studio/schemas/dynamic/purchase_order",
    ]);
  });
});
