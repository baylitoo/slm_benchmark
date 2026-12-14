/** Every error thrown by the SDK is an `AdbiError`. */
export class AdbiError extends Error {
  readonly status?: number;
  readonly detail?: unknown;
  readonly body?: unknown;

  constructor(message: string, init: { status?: number; detail?: unknown; body?: unknown } = {}) {
    super(init.status === undefined ? message : `[${init.status}] ${message}`);
    this.name = new.target.name;
    this.status = init.status;
    this.detail = init.detail;
    this.body = init.body;
  }
}

/** The server could not be reached. */
export class APIConnectionError extends AdbiError {}

/** The request exceeded `timeoutMs`. */
export class APITimeoutError extends APIConnectionError {}

/** The server answered with an error status. */
export class APIStatusError extends AdbiError {}

/** 400 / 413 / 422: the request was rejected as invalid. */
export class InvalidRequestError extends APIStatusError {}

/** 401: missing or wrong API key. */
export class AuthenticationError extends APIStatusError {}

/** 403: the key is valid but not allowed to do this. */
export class PermissionDeniedError extends APIStatusError {}

/** 404: unknown model, schema, workflow, run... */
export class NotFoundError extends APIStatusError {}

/** 409: the resource already exists or is not ready. */
export class ConflictError extends APIStatusError {}

/** 429: rate limit, concurrency limit or quota exceeded. */
export class RateLimitError extends APIStatusError {
  readonly retryAfterSeconds?: number;

  constructor(
    message: string,
    init: { status?: number; detail?: unknown; body?: unknown; retryAfterSeconds?: number },
  ) {
    super(message, init);
    this.retryAfterSeconds = init.retryAfterSeconds;
  }
}

/** 5xx: the server or an upstream model failed. */
export class ServerError extends APIStatusError {}

/** 202 `{status: "loading"}`: the model is cold and loading; retry after `etaSeconds`. */
export class ModelLoadingError extends APIStatusError {
  readonly deployment?: string;
  readonly etaSeconds?: number;

  constructor(
    message: string,
    init: { status?: number; detail?: unknown; body?: unknown; deployment?: string; etaSeconds?: number },
  ) {
    super(message, init);
    this.deployment = init.deployment;
    this.etaSeconds = init.etaSeconds;
  }
}

/** The server reported an error inside an event stream. */
export class StreamError extends AdbiError {
  readonly errorType?: string;
  readonly code?: string;

  constructor(message: string, init: { errorType?: string; code?: string } = {}) {
    super(message);
    this.errorType = init.errorType;
    this.code = init.code;
  }
}

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function retryAfterSeconds(headers: Headers): number | undefined {
  const raw = headers.get("retry-after");
  if (raw === null) return undefined;
  const seconds = Number(raw);
  return Number.isFinite(seconds) ? Math.max(0, seconds) : undefined;
}

function messageAndDetail(body: unknown, text: string, status: number): [string, unknown] {
  if (isObject(body)) {
    if ("detail" in body) {
      const detail = body.detail;
      if (typeof detail === "string") return [detail, detail];
      if (isObject(detail) && typeof detail.message === "string") return [detail.message, detail];
      if (Array.isArray(detail)) {
        const parts = detail.map((item) => {
          if (!isObject(item)) return String(item);
          const loc = Array.isArray(item.loc) ? item.loc.map(String).join(".") : "";
          const msg = typeof item.msg === "string" ? item.msg : JSON.stringify(item);
          return loc ? `${loc}: ${msg}` : msg;
        });
        return [parts.join("; ") || "invalid request", detail];
      }
      return [JSON.stringify(detail), detail];
    }
    const error = body.error;
    if (isObject(error) && typeof error.message === "string") return [error.message, error];
    if (typeof error === "string") return [error, error];
    if (typeof body.message === "string") return [body.message, body];
  }
  return [text.trim().slice(0, 500) || `HTTP ${status}`, body];
}

function loadingPayload(body: unknown): Json | undefined {
  if (!isObject(body)) return undefined;
  if (body.status === "loading") return body;
  if (isObject(body.detail) && body.detail.status === "loading") return body.detail;
  return undefined;
}

/** The error a response stands for, or `undefined` when it is a success. */
export function errorFromResponse(
  status: number,
  headers: Headers,
  text: string,
): AdbiError | undefined {
  if (status < 400 && status !== 202) return undefined;
  let body: unknown;
  try {
    body = text ? JSON.parse(text) : undefined;
  } catch {
    body = undefined;
  }
  if (status === 202) {
    const loading = loadingPayload(body);
    if (!loading) return undefined;
    return new ModelLoadingError(String(loading.message ?? "model is loading"), {
      status,
      detail: loading,
      body,
      deployment: typeof loading.deployment === "string" ? loading.deployment : undefined,
      etaSeconds: typeof loading.eta_seconds === "number" ? loading.eta_seconds : undefined,
    });
  }
  const [message, detail] = messageAndDetail(body, text, status);
  const init = { status, detail, body };
  if (status === 429) {
    return new RateLimitError(message, { ...init, retryAfterSeconds: retryAfterSeconds(headers) });
  }
  if (status === 400 || status === 413 || status === 422) return new InvalidRequestError(message, init);
  if (status === 401) return new AuthenticationError(message, init);
  if (status === 403) return new PermissionDeniedError(message, init);
  if (status === 404) return new NotFoundError(message, init);
  if (status === 409) return new ConflictError(message, init);
  if (status >= 500) return new ServerError(message, init);
  return new APIStatusError(message, init);
}

/** Throws a `StreamError` for `{"type": "error"}` / `{"error": ...}` frames. */
export function raiseStreamError(event: unknown): void {
  if (!isObject(event) || (event.type !== "error" && !("error" in event))) return;
  const error = event.error;
  if (isObject(error)) {
    throw new StreamError(String(error.message ?? "stream failed"), {
      errorType: typeof error.type === "string" ? error.type : undefined,
      code: error.code == null ? undefined : String(error.code),
    });
  }
  if (error != null || event.type === "error") {
    throw new StreamError(String(error ?? "stream failed"));
  }
}
