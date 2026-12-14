import { AdbiClient } from "../src/index.js";

export interface Recorded {
  url: URL;
  method: string;
  headers: Headers;
  body: BodyInit | null | undefined;
  signal?: AbortSignal | null;
}

export type Handler = (req: Recorded, index: number) => Response | Promise<Response>;

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/** A `text/event-stream` response delivered in exactly these chunks. */
export function sse(chunks: string[], onCancel?: () => void): Response {
  const encoder = new TextEncoder();
  let i = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < chunks.length) controller.enqueue(encoder.encode(chunks[i++]));
      else controller.close();
    },
    cancel() {
      onCancel?.();
    },
  });
  return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
}

export function mockClient(handler: Handler, options: Record<string, unknown> = {}) {
  const calls: Recorded[] = [];
  const fetch = async (input: string, init: RequestInit = {}) => {
    const req: Recorded = {
      url: new URL(input),
      method: init.method ?? "GET",
      headers: new Headers(init.headers),
      body: init.body,
      signal: init.signal,
    };
    calls.push(req);
    return handler(req, calls.length - 1);
  };
  const client = new AdbiClient({
    baseUrl: "https://adbi.test/",
    apiKey: "sk-test",
    retryBackoffMs: 0,
    fetch,
    ...options,
  });
  return { client, calls };
}

export function bodyJson(req: Recorded): Record<string, unknown> {
  return JSON.parse(String(req.body)) as Record<string, unknown>;
}

export const extraction = {
  request_id: "req_1",
  schema_name: "invoice",
  model_profile: "store:nuextract3",
  document_hash: null,
  result: { invoice_number: { value: "INV-001", confidence: 0.98 } },
  validation: { valid: true, errors: [], warnings: [] },
  latency_ms: 812,
};
