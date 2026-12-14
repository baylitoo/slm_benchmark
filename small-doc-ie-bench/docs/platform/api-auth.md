# Authentication, limits and errors

Every product shares the same authentication, rate limits and error
conventions, so this page covers them once.

## Base URL

```
https://api.<your-domain>
```

Every path in these docs is relative to this base URL, for example
`https://api.<your-domain>/v1/chat/completions`. A local stack started with
`docker compose up` listens on `http://localhost:8080`.

## Get an API key

Keys are issued in the Studio:

1. Sign in to the Studio.
2. Open **Settings > API keys** and click **Create key**. Give the key a label
   that names the calling system, for example `invoice-agent-prod`.
3. Copy the key now, because the Studio shows the full value only once.
   Keys look like `docie_<prefix>_<secret>`. Later views show only the prefix.

Store the key in a secret manager or an environment variable:

```bash
export ADBI_API_KEY="docie_..."
```

You can also issue keys over the API with `POST /v1/studio/api-keys` and the
body `{"label": "invoice-agent-prod"}`. This route accepts only a signed-in
Studio session or an operator key (one set in the server's `API_KEYS`). A
Studio-issued key cannot create or revoke other keys. That way, a leaked key
cannot mint its own replacement.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/studio/api-keys` | List your keys (masked) |
| `POST` | `/v1/studio/api-keys` | Issue a key; the response is the only one that contains the full value |
| `DELETE` | `/v1/studio/api-keys/{key_id}` | Revoke a key (idempotent) |
| `GET` | `/v1/studio/api-keys/usage?window=24h` | Request counts per key |

## Send the key

| Surface | Header |
|---|---|
| All endpoints | `X-API-Key: $ADBI_API_KEY` |
| OpenAI-compatible endpoints: `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone`, `/v1/models`, everything under `/v1/agents` | `X-API-Key`, **or** `Authorization: Bearer $ADBI_API_KEY` |

The OpenAI-compatible endpoints also accept the bearer form, so a stock OpenAI
SDK works without custom headers:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://api.<your-domain>/v1", api_key=os.environ["ADBI_API_KEY"])
```

Extraction, Studio and `/v1/documents`, `/v1/security`, `/v1/workflows`
endpoints read **only** `X-API-Key`.

A request without a valid key gets:

```http
HTTP/1.1 401 Unauthorized
WWW-Authenticate: ApiKey

{"detail": "A valid API key is required"}
```

## Rate limits

Limits apply per key owner (tenant) over a sliding window. The values below are
the server defaults. An operator can change them with environment variables.

| Budget | Default | Setting |
|---|---|---|
| Write and inference requests (`POST`, `PUT`, `DELETE`) | 60 per 60 s | `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS` |
| Read requests (`GET`) on extraction, Studio and platform endpoints | 600 per 60 s | `TENANT_READ_RATE_LIMIT_REQUESTS` |
| Concurrent in-flight requests | 4 | `TENANT_MAX_CONCURRENT_REQUESTS` |
| Failed authentications per client IP | 20 per 60 s | `AUTH_FAILURE_RATE_LIMIT_REQUESTS` |

The OpenAI-compatible endpoints count every method, `GET /v1/models` included,
against the write and inference budget.

When you exceed a limit, the response is `429`. Rate-limit responses carry
`Retry-After` (seconds):

```json
{"detail": "Tenant request rate limit exceeded"}
```

A concurrency `429` (`"Tenant concurrency limit exceeded"`) has no
`Retry-After`. Retry after one of your in-flight requests finishes. If you fan
out work, keep at most 4 requests in flight per key unless your operator has
raised the limit.

## Upload and payload limits

| Limit | Default | Setting |
|---|---|---|
| Uploaded file size | 25 MB | `MAX_UPLOAD_MB` |
| Request body size | 26 MB | `MAX_REQUEST_BODY_MB` |
| Text input length | 1,000,000 characters | `MAX_TEXT_CHARS` |
| Accepted file types | PDF, TXT, PNG, JPEG, TIFF | `ALLOWED_UPLOAD_MIME_TYPES` |

The server checks each uploaded file's extension against its actual bytes. A
`.pdf` that is really a PNG is rejected with `415`.

## Error shapes

The API uses two error shapes:

**Platform and extraction endpoints** use FastAPI's shape:

```json
{"detail": "File too large. Max 26214400 bytes"}
```

**OpenAI-compatible endpoints** (`/v1/chat/completions`, `/v1/embeddings`,
`/v1/rerank`, `/v1/systemone`, `/v1/agents/...`) use OpenAI's shape, so OpenAI
SDKs raise their usual exception types:

```json
{"error": {"message": "missing required 'model' field (an embedding deployment)", "type": "invalid_request_error", "code": null}}
```

| Status | Meaning | What to do |
|---|---|---|
| `400` | Malformed request, or a request blocked by a security agent (`pii_blocked`, `unsafe_blocked`) | Fix the request; do not retry as-is |
| `401` | Missing or invalid key | Check the header name and the key |
| `403` | The key may not perform this action, such as issuing keys | Use a Studio session or operator key |
| `404` | Unknown model, agent, schema or run | Check the name with the matching list endpoint |
| `409` | The resource already exists (for example, a saved schema name) | Use `PUT` to update it |
| `413` | Payload over a size limit | Split the document or text |
| `415` | Unsupported file type, or the content does not match the extension | Send PDF, TXT, PNG, JPEG or TIFF |
| `422` | Validation error; `detail` lists the offending fields | Fix the listed fields |
| `429` | Rate or concurrency limit | Back off; honor `Retry-After` |
| `503` | A dependency is not configured or not reachable (database, job queue) | Contact the operator |

### `202 Accepted`: the model is loading

The platform unloads models that sit idle to free memory. The first request to
an unloaded model starts it and returns right away:

```http
HTTP/1.1 202 Accepted

{"status": "loading", "deployment": "nuextract3", "eta_seconds": 20.0,
 "message": "Model 'nuextract3' is starting — this can take a moment the first time. Retry in ~20s."}
```

Treat `202` as "retry after `eta_seconds`". It is not an error. The
OpenAI-compatible endpoints return the body shown above. The extraction
endpoints (`/v1/extract/*`) return the same object wrapped in `detail`:
`{"detail": {"status": "loading", ...}}`. This helper handles both:

```python
import time
import httpx

def post_with_warmup(client: httpx.Client, path: str, **kwargs) -> httpx.Response:
    for _ in range(10):
        response = client.post(path, **kwargs)
        if response.status_code != 202:
            response.raise_for_status()
            return response
        body = response.json()
        info = body.get("detail", body) if isinstance(body.get("detail"), dict) else body
        time.sleep(max(1.0, float(info.get("eta_seconds", 5))))
    raise TimeoutError(f"{path}: model did not finish loading")
```

## A shared client

The Python examples in these docs use this client:

```python
import os
import httpx

client = httpx.Client(
    base_url="https://api.<your-domain>",
    headers={"X-API-Key": os.environ["ADBI_API_KEY"]},
    timeout=httpx.Timeout(120.0, connect=10.0),
)
```

Extraction on CPU can take tens of seconds for a multi-page document. Keep the
read timeout generous.
