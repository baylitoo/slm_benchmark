import {
  AdbiError,
  APIConnectionError,
  APITimeoutError,
  errorFromResponse,
  retryAfterSeconds,
} from "./errors.js";
import { DONE, SSEDecoder } from "./sse.js";

export const VERSION = "0.1.0";

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface ClientOptions {
  /** Platform URL, e.g. `https://inference.example.com`. Falls back to `ADBI_BASE_URL`. */
  baseUrl?: string;
  /** Sent as `X-API-Key`. Falls back to `ADBI_API_KEY`. */
  apiKey?: string;
  /** Per-request timeout; for streams, the longest silence allowed between chunks. Default 120 s. */
  timeoutMs?: number;
  /** Retries for idempotent calls on 502/503/504 and network failures. Default 2. */
  maxRetries?: number;
  /** First retry delay; doubles per attempt (with jitter). Default 500 ms. */
  retryBackoffMs?: number;
  /** Extra headers sent with every request. */
  headers?: Record<string, string>;
  /** Custom `fetch` (tests, proxies, older runtimes). Defaults to `globalThis.fetch`. */
  fetch?: FetchLike;
}

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

export type Query = Record<string, string | number | boolean | null | undefined>;

export interface Call<T> {
  method: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  path: string;
  query?: Query;
  json?: unknown;
  form?: FormData;
  /** Safe to repeat: retried on 502/503/504 and network failures. */
  retry?: boolean;
  parse?: (body: unknown) => T;
}

const RETRYABLE = new Set([502, 503, 504]);

function env(name: string): string | undefined {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return proc?.env?.[name];
}

function sleep(ms: number): Promise<void> {
  return ms > 0 ? new Promise((resolve) => setTimeout(resolve, ms)) : Promise.resolve();
}

function isAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

/** An AbortSignal that fires on the caller's signal or after `ms` without `touch()`. */
class Deadline {
  readonly controller = new AbortController();
  timedOut = false;
  private timer?: ReturnType<typeof setTimeout>;
  private readonly onAbort = () => this.controller.abort();

  constructor(
    private readonly ms: number,
    private readonly outer?: AbortSignal,
  ) {
    if (outer?.aborted) this.controller.abort();
    outer?.addEventListener("abort", this.onAbort);
    this.touch();
  }

  get signal(): AbortSignal {
    return this.controller.signal;
  }

  touch(): void {
    clearTimeout(this.timer);
    if (this.ms > 0) {
      this.timer = setTimeout(() => {
        this.timedOut = true;
        this.controller.abort();
      }, this.ms);
    }
  }

  /** Disarm until the next `touch()`: time spent outside a network read is not idle time. */
  pause(): void {
    clearTimeout(this.timer);
  }

  clear(): void {
    clearTimeout(this.timer);
    this.outer?.removeEventListener("abort", this.onAbort);
  }
}

export class HTTP {
  readonly baseUrl: string;
  private readonly headers: Record<string, string>;
  private readonly fetchImpl: FetchLike;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly retryBackoffMs: number;

  constructor(options: ClientOptions = {}) {
    const baseUrl = options.baseUrl ?? env("ADBI_BASE_URL");
    if (!baseUrl) throw new AdbiError("baseUrl is required (or set ADBI_BASE_URL)");
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    const apiKey = options.apiKey ?? env("ADBI_API_KEY");
    this.headers = {
      Accept: "application/json",
      ...(apiKey ? { "X-API-Key": apiKey } : {}),
      ...options.headers,
    };
    const fetchImpl = options.fetch ?? (globalThis.fetch as FetchLike | undefined);
    if (!fetchImpl) throw new AdbiError("no fetch implementation: pass options.fetch");
    this.fetchImpl = fetchImpl;
    this.timeoutMs = options.timeoutMs ?? 120_000;
    this.maxRetries = options.maxRetries ?? 2;
    this.retryBackoffMs = options.retryBackoffMs ?? 500;
  }

  url(path: string, query?: Query): string {
    let url = this.baseUrl + path;
    if (query) {
      const params = new URLSearchParams();
      for (const [key, value] of Object.entries(query)) {
        if (value !== undefined && value !== null) params.append(key, String(value));
      }
      const qs = params.toString();
      if (qs) url += `?${qs}`;
    }
    return url;
  }

  private init(call: Call<unknown>, signal: AbortSignal, accept?: string): RequestInit {
    const headers: Record<string, string> = { ...this.headers };
    if (accept) headers.Accept = accept;
    let body: BodyInit | undefined;
    if (call.form) {
      body = call.form;
    } else if (call.json !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(call.json);
    }
    return { method: call.method, headers, body, signal };
  }

  private delay(attempt: number, retryAfter?: number): number {
    if (retryAfter !== undefined) return Math.min(retryAfter, 60) * 1000;
    if (this.retryBackoffMs <= 0) return 0;
    return Math.min(this.retryBackoffMs * 2 ** attempt, 30_000) * (0.5 + Math.random() / 2);
  }

  async run<T>(call: Call<T>, options: RequestOptions = {}): Promise<T> {
    const label = `${call.method} ${call.path}`;
    for (let attempt = 0; ; attempt++) {
      const deadline = new Deadline(options.timeoutMs ?? this.timeoutMs, options.signal);
      let response: Response;
      let text: string;
      try {
        response = await this.fetchImpl(this.url(call.path, call.query), this.init(call, deadline.signal));
        text = await response.text();
      } catch (error) {
        if (deadline.timedOut) throw new APITimeoutError(`${label} timed out`);
        if (isAbort(error) || options.signal?.aborted) throw error;
        if (call.retry && attempt < this.maxRetries) {
          await sleep(this.delay(attempt));
          continue;
        }
        throw new APIConnectionError(`${label}: ${error instanceof Error ? error.message : String(error)}`);
      } finally {
        deadline.clear();
      }
      if (call.retry && RETRYABLE.has(response.status) && attempt < this.maxRetries) {
        await sleep(this.delay(attempt, retryAfterSeconds(response.headers)));
        continue;
      }
      const error = errorFromResponse(response.status, response.headers, text);
      if (error) throw error;
      let body: unknown = undefined;
      if (text) {
        try {
          body = JSON.parse(text);
        } catch {
          throw new AdbiError(`expected JSON from ${label}, got ${text.slice(0, 200)}`, {
            status: response.status,
          });
        }
      }
      return call.parse ? call.parse(body) : (body as T);
    }
  }

  /** Server-sent events as parsed JSON payloads; never retried. */
  async *stream<T>(call: Call<T>, options: RequestOptions = {}): AsyncGenerator<T, void, undefined> {
    const label = `${call.method} ${call.path}`;
    const deadline = new Deadline(options.timeoutMs ?? this.timeoutMs, options.signal);
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      const response = await this.fetchImpl(
        this.url(call.path, call.query),
        this.init(call, deadline.signal, "text/event-stream"),
      );
      if (response.status >= 400 || response.status === 202) {
        const error = errorFromResponse(response.status, response.headers, await response.text());
        if (error) throw error;
      }
      if (!response.body) throw new AdbiError(`${label}: response has no body`);
      reader = response.body.getReader();
      const decoder = new TextDecoder();
      const sse = new SSEDecoder();
      const parse = call.parse ?? ((body: unknown) => body as T);
      for (;;) {
        deadline.touch();
        const { done, value } = await reader.read();
        deadline.pause();
        const events = done ? sse.feed(decoder.decode()).concat(sse.close()) : sse.feed(decoder.decode(value, { stream: true }));
        for (const event of events) {
          if (event === DONE) return;
          yield parse(event);
        }
        sse.raisePending();
        if (done) return;
      }
    } catch (error) {
      if (deadline.timedOut) throw new APITimeoutError(`${label}: no data for ${options.timeoutMs ?? this.timeoutMs} ms`);
      if (error instanceof AdbiError || isAbort(error) || options.signal?.aborted) throw error;
      throw new APIConnectionError(`${label}: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      deadline.clear();
      if (reader) await reader.cancel().catch(() => undefined);
    }
  }
}
