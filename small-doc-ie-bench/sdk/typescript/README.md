# @adbi/platform

TypeScript client for the ADBI AI Platform API. It covers extraction, inference, document intelligence, AI security and workflows.

It has no runtime dependencies and ships as ESM. It runs on Node 18+, Deno, Bun, browsers and edge runtimes: anywhere with `fetch`.

```ts
import { AdbiClient, ModelLoadingError } from "@adbi/platform";

const adbi = new AdbiClient({
  baseUrl: "https://inference.example.com", // or ADBI_BASE_URL
  apiKey: process.env.ADBI_API_KEY,         // sent as X-API-Key
  timeoutMs: 60_000,
});

// Structured extraction
const invoice = await adbi.extract.file(pdfBlob, { schema_name: "invoice" });

// Live extraction stream: phase / delta / reset frames, then one result frame
for await (const event of adbi.extract.stream({ file: pdfBlob, deployment: "nuextract3" })) {
  if (event.type === "result") console.log(event.result.result);
}

// Inference (OpenAI-compatible)
const reply = await adbi.chat.completions.create({
  model: "lfm2.5-350m",
  messages: [{ role: "user", content: "Summarize this clause." }],
});

// Document intelligence
const parsed = await adbi.documents.parse(scan, { strategy: "rapidocr", formats: ["text", "blocks"] });
const { chunks } = await adbi.documents.chunk({ text: parsed.text ?? "", strategy: "hierarchical" });

// AI security
const pii = await adbi.security.detectPii({ text: "Call Jane at +33 6 12 34 56 78" });
const masked = await adbi.security.anonymize({ text: "Jane Doe", reversible: true });
const verdict = await adbi.security.checkGuardrails({ text: userPrompt });

// Workflows
const { run_id } = await adbi.workflows.run("invoice-intake", { input: { url: "s3://in/a.pdf" } });
const run = await adbi.workflows.wait(run_id);
await adbi.schedules.create({ name: "Nightly", workflow: "invoice-intake", cron: "0 2 * * *" });
```

## Namespaces

| Namespace | Methods |
| --- | --- |
| `extract` | `file`, `text`, `stream`, `streamResult`, `studio`, `studioRuns`, `studioWait` |
| `schemas` | `save` (`overwrite`), `get`, `list`, `delete` |
| `chat.completions` | `create` (`stream: true` returns an async iterator) |
| `embeddings`, `rerank` | `create` / `rerank(...)` on a deployed model |
| `documents` | `parse`, `parseStrategies`, `chunk`, `chunkStrategies`, `embed`, `embedModels` |
| `collections` | `list`, `create`, `get`, `update`, `delete`, `addDocuments`, `documents`, `deleteDocument`, `search`, `ask` |
| `security` | `detectPii`, `piiEntities`, `piiModels`, `anonymize`, `anonymizeOptions`, `deanonymize`, `checkGuardrails`, `guardrailChecks`, `guardrailModels`, `audit`, `auditSummary` |
| `workflows` | `list`, `get`, `create`, `update`, `save`, `delete`, `validate`, `steps`, `run`, `runs`, `getRun`, `cancelRun`, `wait` |
| `schedules` (also `workflows.schedules`) | `list`, `get`, `create`, `update`, `delete`, `preview`, `trigger` |
| `templates` (also `workflows.templates`) | `list` (`industry`), `get`, `install` (`name`) |

Request fields use the server's snake_case names. Every method takes an optional last argument `{ signal, timeoutMs }`.

## Errors and retries

Every error is an `AdbiError`. HTTP errors map to subclasses:

| Error class | Status |
| --- | --- |
| `InvalidRequestError` | 400, 413, 422 |
| `AuthenticationError` | 401 |
| `PermissionDeniedError` | 403 |
| `NotFoundError` | 404 |
| `ConflictError` | 409 |
| `RateLimitError` | 429, with `retryAfterSeconds` |
| `ServerError` | 5xx |

A few cases have their own errors:

- **Cold model.** The server answers 202 with `status: "loading"` and the client throws `ModelLoadingError`. Retry after `etaSeconds`.
- **Failure inside a stream.** The client throws `StreamError`.
- **Network failure.** The client throws `APIConnectionError`.
- **Timeout.** The client throws `APITimeoutError`.

Only idempotent calls are retried: reads, deletes, updates, and side-effect-free compute such as parse, chunk, embed, PII detection and guardrails. They are retried `maxRetries` times (default 2) on 502/503/504 and on network failures, with exponential backoff that honors `Retry-After`. Creates, run starts, anonymize, chat and streams are never retried.

For streams, `timeoutMs` is the longest silence allowed between chunks. The server sends a keepalive comment every 10 s.

## Development

```bash
npm test          # vitest, mocked fetch
npm run typecheck
npm run build     # dist/ (ESM + .d.ts)
```
