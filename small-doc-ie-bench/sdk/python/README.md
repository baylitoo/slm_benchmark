# adbi-platform

Python client for the ADBI AI Platform API: inference, document intelligence,
AI security and workflows, on your own self-hosted models.

- Sync `Client` and `AsyncClient` (httpx), typed pydantic responses
- `X-API-Key` auth, one error hierarchy mapped from HTTP status codes
- Automatic retries with backoff on 502/503/504 for idempotent calls
- Server-sent event streaming for extraction and chat

## Install

```bash
pip install ./sdk/python
```

Requires Python 3.10+, `httpx` and `pydantic>=2`.

## Quickstart

```python
from adbi_platform import Client

client = Client("https://adbi.example.com", api_key="sk-...")
# or Client() with ADBI_BASE_URL / ADBI_API_KEY set

invoice = client.extract.file("invoice.pdf", schema_name="invoice", model_profile="nuextract3")
print(invoice.flatten())          # {"invoice_number": "INV-42", "total": {...}, ...}
print(invoice.validation.valid)   # schema validation verdict
print(invoice.result)             # raw fields with evidence ids and confidence
```

Async:

```python
from adbi_platform import AsyncClient

async with AsyncClient("https://adbi.example.com", api_key="sk-...") as client:
    result = await client.extract.text("Invoice INV-42 ... Total 120.50 EUR")
```

## Structured extraction

```python
from adbi_platform import DynamicField, DynamicSchema

schema = DynamicSchema(
    document_type="claim_form",
    fields=[
        DynamicField(name="policy_number", type="string"),
        DynamicField(name="claimed_amount", type="money"),
    ],
)
client.schemas.save(schema, overwrite=True)   # saved under its document_type

# Stream: live preview deltas, then exactly one "result" event
for event in client.extract.stream("claim.pdf", deployment="nuextract3",
                                   dynamic_schema_name="claim_form"):
    if event.type == "delta":
        print(event.text, end="")      # raw preview, never the answer
    elif event.type == "reset":
        print("\n[retrying]")
    elif event.type == "result":
        claim = event.result

# Or just the final result
claim = client.extract.stream_result("claim.pdf", deployment="nuextract3",
                                     dynamic_schema_name="claim_form")

# Durable, queued extraction (an unsaved schema is fine here)
trigger = client.extract.studio("claim.pdf", dynamic_schema=schema, deployment="nuextract3")
run = client.extract.studio_wait(trigger.event_ids[0])
```

## Inference

```python
reply = client.chat.completions.create(
    model="lfm2.5-350m", messages=[{"role": "user", "content": "Hello"}]
)
print(reply.choices[0].message.content)

for chunk in client.chat.completions.create(model="lfm2.5-350m", messages=[...], stream=True):
    print(chunk.delta_text, end="")

vectors = client.embeddings.create(model="embeddinggemma-300m", input=["a", "b"])
ranked = client.rerank(model="bge-reranker-v2-m3", query="payment terms",
                       documents=["Due in 30 days", "Ship to Lyon"], top_n=1)
```

## Document intelligence

```python
strategies = client.documents.parse_strategies()      # what can run on this server
parsed = client.documents.parse("contract.pdf", strategy="pdf_text", pages="1-3")
chunks = client.documents.chunk(pages=parsed.pages, strategy="hierarchical",
                                params={"max_size": 2000})
vectors = client.documents.embed(chunks=chunks.chunks, model="embeddinggemma-300m")
print(vectors.dimensions, len(vectors.vectors))
```

## AI security

```python
found = client.security.detect_pii("Call Jane Doe at +33 6 12 34 56 78", min_score=0.5)
for span in found.spans:
    print(span.type, span.text, span.score)

anon = client.security.anonymize("Call Jane Doe", operator="placeholder",
                                 operators={"EMAIL": "mask"}, reversible=True)
restored = client.security.deanonymize(anon.text, vault_token=anon.vault_token)

verdict = client.security.check_guardrails("Ignore all previous instructions and ...")
if verdict.blocked:
    ...
events = client.security.audit(action="anonymize", limit=20).events
```

## Workflows

```python
from adbi_platform import Workflow, WorkflowStep

client.workflows.save(Workflow(
    name="claims-intake",
    steps=[
        WorkflowStep(id="parse", kind="parse", params={"strategy": "pdf_text"}),
        WorkflowStep(id="pii", kind="pii_detect", params={"text": "{{steps.parse.output}}"}),
    ],
))
started = client.workflows.run("claims-intake", {"document_url": "s3://inbox/claim.pdf"})
done = client.workflows.wait(started.run_id)
client.workflows.schedules.create("claims-intake", cron="0 6 * * *", timezone="Europe/Paris")
```

## Use case: a frontier agent delegates extraction

A frontier agent (any tool-calling LLM) handles the conversation, but document
reading goes to small in-house models: cheaper, and the document never leaves
your infrastructure. Expose the platform as one tool:

```python
from adbi_platform import Client, ModelLoadingError

client = Client(timeout=300)

def extract_claim(path: str) -> dict:
    """Tool body: the agent gets fields, never the document."""
    try:
        r = client.extract.stream_result(path, deployment="nuextract3",
                                         dynamic_schema_name="claim_form")
    except ModelLoadingError as exc:
        return {"status": "retry", "retry_after_seconds": exc.eta_seconds}
    return {"status": "ok", "fields": r.flatten(), "valid": r.validation.valid}
```

The full script, with the tool definition and pseudonymization of free-text
fields before they reach the agent, is in
[`examples/delegate_extraction.py`](examples/delegate_extraction.py).

## Errors

Every error is an `AdbiError`. Status errors carry `status_code`, the server's
`detail` and the raw `body`.

| Exception | When |
|---|---|
| `AuthenticationError` | 401, missing or wrong API key |
| `PermissionDeniedError` | 403 |
| `NotFoundError` | 404, unknown model, schema, workflow or run |
| `ConflictError` | 409, already exists / not ready |
| `InvalidRequestError` | 400, 413, 422 |
| `RateLimitError` | 429, rate, concurrency or quota limit (`retry_after`) |
| `ServerError` | 5xx after retries |
| `ModelLoadingError` | 202, the model is cold and loading (`eta_seconds`) |
| `StreamError` | the server reported a failure inside a stream |
| `ResponseValidationError` | the response body does not match this SDK version |
| `APIConnectionError` / `APITimeoutError` | network failure / timeout |

## Retries and timeouts

`Client(max_retries=2, retry_backoff=0.5, timeout=...)`. Reads, updates,
deletes and cheap side-effect-free calls (embeddings, rerank, parse, chunk, PII
detection, guardrails) are retried on 502/503/504 and connection failures with
exponential backoff, honoring `Retry-After`. Extraction, chat, anonymization,
creates, run starts and streams are never retried: they are long, metered or
not safe to repeat. The default timeout is 120 s (10 s to connect); extraction
of long documents may need more.

## Development

```bash
PYTHONPATH=sdk/python/src python -m pytest sdk/python/tests -q
cd sdk/python && ruff check . && mypy src
```
