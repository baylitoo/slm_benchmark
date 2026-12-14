# Document Intelligence

Document Intelligence turns PDFs, scans and text into validated JSON. It runs
OCR, sends the text to a small extraction model such as `nuextract3`, checks
the result against a schema, and links each field to its evidence on the page.
Parse, chunk and embed endpoints for retrieval pipelines are in progress.

**Use it when** an agent has to read documents: invoices, identity cards,
contracts, forms. Do not pass the PDF to a frontier model. Ask for the fields
you need and get back typed values with confidence scores, for a fraction of
the cost, and the document never leaves your infrastructure.

Python examples use the shared `client` from
[Authentication](api-auth.md#a-shared-client).

## Endpoints

| Method | Path | Purpose | Status |
|---|---|---|---|
| `POST` | `/v1/extract/file` | Upload a file (multipart), get structured fields back | Available |
| `POST` | `/v1/extract/text` | Send text (and optional OCR blocks), get structured fields back | Available |
| `POST` | `/v1/extract/stream` | Same as `text`/`file` as JSON, streamed over SSE with a live preview | Available |
| `POST` | `/v1/studio/extract` | Queue an extraction as a durable job; supports an inline custom schema | Available |
| `GET` | `/v1/studio/runs/{event_id}` | Status and result of a queued extraction | Available |
| `GET` | `/v1/capabilities` | Server limits and available OCR backends | Available |
| `GET` | `/v1/schemas` | Built-in schema names (`invoice`, `identity_card`) | Available |
| `GET` | `/v1/schemas/{name}` | JSON Schema of a built-in schema | Available |
| `GET` `POST` | `/v1/studio/schemas/dynamic` | List or save custom schemas | Available |
| `GET` `PUT` `DELETE` | `/v1/studio/schemas/dynamic/{name}` | Read, update or delete a custom schema | Available |
| `POST` | `/v1/documents/parse` | File to pages, text, markdown and layout blocks | In progress (#673) |
| `POST` | `/v1/documents/chunk` | Text to retrieval-ready chunks | In progress (#674) |
| `POST` | `/v1/documents/embed` | Chunks, page images or PDFs to vectors | In progress (#675) |

## Choose an extraction endpoint

| You have | You want | Use |
|---|---|---|
| A file, a built-in schema | One blocking call | `POST /v1/extract/file` |
| Text or OCR output, any schema (built-in or inline custom) | One blocking call | `POST /v1/extract/text` |
| Text or a file, a UI showing progress | A live preview while the model writes | `POST /v1/extract/stream` |
| Many documents, or a cold model, or a long PDF | A durable job you can poll | `POST /v1/studio/extract` |

## Extract from a file

**Status: available**

`POST /v1/extract/file` takes `multipart/form-data`:

| Field | Required | Default | Notes |
|---|---|---|---|
| `file` | yes | none | PDF, PNG, JPEG, TIFF or TXT, up to 25 MB |
| `schema_name` | no | `invoice` | A built-in schema: `invoice` or `identity_card` |
| `model_profile` | no | server default | A model profile or deployment name, for example `nuextract3` |
| `routing_policy` | no | none | A saved routing policy (escalates to a larger model on low confidence). Cannot be combined with `model_profile` |
| `ocr_backend` | no | server default | `liteparse` (alias `pdf_text`, born-digital PDFs), `tesseract`, `paddleocr`, or a served OCR model (`xiaomi`, `minicpm`). `GET /v1/capabilities` lists which ones this server has |
| `language` | no | auto | Document language hint, for example `fr` |

```bash
curl -s https://api.<your-domain>/v1/extract/file \
  -H "X-API-Key: $ADBI_API_KEY" \
  -F "file=@facture_FA-2024-0193.pdf" \
  -F "schema_name=invoice" \
  -F "model_profile=nuextract3" \
  -F "language=fr"
```

```python
with open("facture_FA-2024-0193.pdf", "rb") as pdf:
    response = client.post(
        "/v1/extract/file",
        files={"file": ("facture_FA-2024-0193.pdf", pdf, "application/pdf")},
        data={"schema_name": "invoice", "model_profile": "nuextract3", "language": "fr"},
    )
response.raise_for_status()
invoice = response.json()["result"]
print(invoice["total_ttc"]["amount"], invoice["total_ttc"]["currency"])  # 1440.00 EUR
```

### Response

Every extraction endpoint returns the same `ExtractionResponse`:

```json
{
  "request_id": "6f1c2a9e-...",
  "schema_name": "invoice",
  "model_profile": "nuextract3",
  "document_hash": "sha256:...",
  "result": {
    "document_type": "invoice",
    "invoice_number": {"value": "FA-2024-0193", "evidence_ids": ["p1-b4"], "confidence": 0.97},
    "vendor_name": {"value": "Atelier Durand SARL", "evidence_ids": ["p1-b1"], "confidence": 0.95},
    "vendor_tax_id": {"value": "FR40303265045", "evidence_ids": ["p1-b2"], "confidence": 0.93},
    "issue_date": {"value": "2024-03-31", "evidence_ids": ["p1-b5"], "confidence": 0.96},
    "subtotal": {"amount": "1200.00", "currency": "EUR", "evidence_ids": ["p1-b20"], "confidence": 0.94},
    "vat_rate": {"value": "20", "evidence_ids": ["p1-b21"], "confidence": 0.9},
    "vat_amount": {"amount": "240.00", "currency": "EUR", "evidence_ids": ["p1-b21"], "confidence": 0.94},
    "total_ttc": {"amount": "1440.00", "currency": "EUR", "evidence_ids": ["p1-b22"], "confidence": 0.95},
    "line_items": [
      {"description": {"value": "Maintenance mensuelle - mars", "evidence_ids": ["p1-b12"], "confidence": 0.92},
       "quantity": {"value": "1", "evidence_ids": ["p1-b12"], "confidence": 0.9},
       "unit_price": {"amount": "1200.00", "currency": "EUR", "evidence_ids": ["p1-b12"], "confidence": 0.9},
       "line_total": {"amount": "1200.00", "currency": "EUR", "evidence_ids": ["p1-b12"], "confidence": 0.9}}
    ],
    "extraction_notes": []
  },
  "validation": {"valid": true, "errors": [], "warnings": []},
  "usage": {"prompt_tokens": 1834, "completion_tokens": 412, "total_tokens": 2246},
  "latency_ms": 8421,
  "response_format_style": "json_schema"
}
```

- Text fields are `{value, evidence_ids, confidence}`. Money fields are
  `{amount, currency, evidence_ids, confidence}`. Amounts are decimal strings,
  so do not parse them as floats when you do accounting.
- `evidence_ids` point to OCR blocks on the page, which lets a reviewer check a value.
- `validation.valid` is `false` when the output fails the schema or a
  consistency check. The messages are in `validation.errors` and
  `validation.warnings`. Route invalid results to human review instead of
  dropping them.
- `routing` is present when you used a `routing_policy`. It shows which stage
  answered and why.

`/v1/extract/file` accepts **built-in schemas only**. For a custom schema, use
`/v1/extract/text`, `/v1/extract/stream` (saved schema) or `/v1/studio/extract`.

## Extract from text with a custom schema

**Status: available**

`POST /v1/extract/text` takes JSON. Set `schema_mode: "dynamic"` and pass a
`dynamic_schema` to extract fields that no built-in schema covers:

```bash
curl -s https://api.<your-domain>/v1/extract/text \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "text": "BON DE COMMANDE N° BC-88412 du 12/02/2024. Fournisseur : Atelier Durand SARL. Livraison : 15 rue des Lilas, 69003 Lyon. Total HT : 1 200,00 EUR.",
    "schema_mode": "dynamic",
    "dynamic_schema": {
      "document_type": "purchase_order",
      "fields": [
        {"name": "order_number", "type": "string"},
        {"name": "order_date", "type": "date"},
        {"name": "supplier", "type": "string"},
        {"name": "delivery_address", "type": "string"},
        {"name": "total_excl_tax", "type": "money"}
      ]
    },
    "model_profile": "nuextract3",
    "language": "fr"
  }'
```

| Field | Notes |
|---|---|
| `text` | Up to 1,000,000 characters |
| `ocr_blocks` | Optional pre-computed OCR blocks, which enable evidence links |
| `schema_name` | A built-in schema when `schema_mode` is `static` (default) |
| `schema_mode` | `static` or `dynamic` |
| `dynamic_schema` | A `DynamicSchemaSpec`; see [Custom schemas](#custom-schemas) |
| `model_profile`, `routing_policy`, `language` | As for `/v1/extract/file` |
| `metadata` | Up to 50 string key/value pairs, stored with the audit record |

## Stream an extraction

**Status: available**

`POST /v1/extract/stream` takes JSON (`text`, or `content_b64` + `filename`)
and answers with server-sent events. Use it when a user is watching the
extraction.

| Field | Notes |
|---|---|
| `text` or `content_b64` | One is required. `content_b64` is the base64 file; set `filename` so the type is known |
| `schema_name` | Built-in schema (default `invoice`) |
| `dynamic_schema_name` | A **saved** custom schema; takes precedence over `schema_name` |
| `deployment` / `model_profile` | The model to use |
| `routing_policy`, `ocr_backend`, `language` | As above |
| `parallel_extraction` | `true` splits the schema across parallel calls; faster on large schemas, no live preview |

The stream sends:

```
data: {"type": "phase", "phase": "processing"}

data: {"type": "delta", "text": "{\"invoice_number\": {\"value\": \"FA-20"}

: keepalive

data: {"type": "reset"}

data: {"type": "result", "result": { ...ExtractionResponse... }}

data: [DONE]
```

| Frame | Meaning |
|---|---|
| `phase` | Processing started |
| `delta` | Raw model output as it is generated. Display it as a preview only; never parse it as the result |
| `reset` | The model retried; clear the preview buffer |
| `result` | The final, validated `ExtractionResponse`. **This is the result** |
| `error` | `{"type": "error", "error": {"message", "type", "code"}}`; the extraction failed |
| `: keepalive` | An SSE comment sent every 10 s while the model is busy; ignore it |
| `data: [DONE]` | End of stream |

```python
import json

with client.stream("POST", "/v1/extract/stream", json={
    "text": open("facture.txt", encoding="utf-8").read(),
    "schema_name": "invoice",
    "deployment": "nuextract3",
}) as response:
    response.raise_for_status()
    for line in response.iter_lines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue  # skips ": keepalive" comments and blank lines
        frame = json.loads(line[6:])
        if frame["type"] == "result":
            invoice = frame["result"]["result"]
        elif frame["type"] == "error":
            raise RuntimeError(frame["error"]["message"])
```

A cold deployment answers `202` before the stream starts. See
[202 Accepted](api-auth.md#202-accepted-the-model-is-loading). Validation
errors (`400`, `404`, `413`, `422`) are also ordinary HTTP responses. Only
failures during extraction arrive as `error` frames.

## Queue an extraction job

**Status: available**

`POST /v1/studio/extract` queues the extraction as a durable job and returns
at once. If the model is not loaded, the job loads it and waits instead of
answering `202`. Use this endpoint for batches, long PDFs, and schemas you have
not saved (inline `dynamic_schema`).

Body: the same fields as `/v1/extract/stream`, plus `dynamic_schema` (an
inline `DynamicSchemaSpec`, nothing saved). Precedence:
`dynamic_schema` > `dynamic_schema_name` > `schema_name`.

```bash
curl -s https://api.<your-domain>/v1/studio/extract \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d "{\"content_b64\": \"$(base64 -w0 facture_FA-2024-0193.pdf)\", \"filename\": \"facture_FA-2024-0193.pdf\", \"schema_name\": \"invoice\", \"deployment\": \"nuextract3\"}"
```

```json
{"event_ids": ["01JF3K8Q2V6X..."], "channel": "extract:5b0c...", "topics": ["status", "progress", "result", "error"]}
```

Poll the run with the first event id:

```python
import base64, time

job = client.post("/v1/studio/extract", json={
    "content_b64": base64.b64encode(open("facture_FA-2024-0193.pdf", "rb").read()).decode(),
    "filename": "facture_FA-2024-0193.pdf",
    "schema_name": "invoice",
    "deployment": "nuextract3",
}).json()
event_id = job["event_ids"][0]

while True:
    runs = client.get(f"/v1/studio/runs/{event_id}").json()
    run = runs[0] if isinstance(runs, list) and runs else None
    if run and run.get("status") in ("Completed", "Failed"):
        break
    time.sleep(2)

if run["status"] == "Failed":
    raise RuntimeError(run["error"])
invoice = run["output"]["result"]
```

When the job finishes, `GET /v1/studio/runs/{event_id}` returns
`[{"run_id", "status": "Completed" | "Failed", "output", "error"}]`, and
`output` is the `ExtractionResponse`. While the job is still running, the
response is the job engine's own run listing. Keep polling until `status` is
`Completed` or `Failed`. Runs are scoped to the key owner, so someone else's
event id returns `404`.

## Custom schemas

**Status: available**

A `DynamicSchemaSpec` is flat JSON:

| Field | Rules |
|---|---|
| `document_type` | snake_case, at most 64 chars. **This is the schema's name** when saved |
| `fields` | 1 to 40 fields |
| `fields[].name` | snake_case, unique; `document_type` and `extraction_notes` are reserved |
| `fields[].type` | `string`, `date`, `number`, `money`, `object`, `list` |
| `fields[].description` | Optional hint to the model, at most 300 chars |
| `fields[].fields` | Required for `object` and `list` (nested fields); forbidden for scalars |

Save a schema once, then reference it by name:

```bash
curl -s https://api.<your-domain>/v1/studio/schemas/dynamic \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "document_type": "purchase_order",
    "fields": [
      {"name": "order_number", "type": "string", "description": "N° de bon de commande"},
      {"name": "order_date", "type": "date"},
      {"name": "supplier", "type": "string"},
      {"name": "lines", "type": "list", "fields": [
        {"name": "label", "type": "string"},
        {"name": "quantity", "type": "number"},
        {"name": "unit_price", "type": "money"}
      ]},
      {"name": "total_excl_tax", "type": "money"}
    ]
  }'
```

```json
{"name": "purchase_order", "spec": {"document_type": "purchase_order", "fields": [{"name": "order_number", "type": "string", "description": "N° de bon de commande", "fields": []}]}, "created_at": "2026-12-14T09:00:00+00:00", "updated_at": "2026-12-14T09:00:00+00:00"}
```

Then pass `"dynamic_schema_name": "purchase_order"` to `/v1/extract/stream` or
`/v1/studio/extract`. A second `POST` with the same `document_type` returns
`409`. To edit a schema, use `PUT /v1/studio/schemas/dynamic/purchase_order`;
the body's `document_type` must equal the name in the path.

## Parse

**Status: in progress (#673)**

`POST /v1/documents/parse` will return a document's pages, text, markdown and
layout blocks with bounding boxes, without extraction. You choose a strategy:
`pdf_text`/liteparse for born-digital PDFs, `tesseract` or `paddle` OCR for
scans, or a served vision OCR model. The endpoint will also list the available
strategies. Use it when an agent needs the document's text, for example to
quote or summarize it, instead of fields.

## Chunk

**Status: in progress (#674)**

`POST /v1/documents/chunk` will split parsed text into retrieval-ready chunks.
The strategies are `hierarchical`, `fixed` (size and overlap), `sentence`,
`markdown` (by header) and `semantic` (embedding-based boundaries).

## Embed

**Status: in progress (#675)**

`POST /v1/documents/embed` will vectorize text chunks with a deployed text
embedding model, and page images or PDF pages with a multimodal embedding
model when one is deployed. Without a multimodal model, it will parse, chunk
and embed the text instead. Until then, call
[`POST /v1/embeddings`](inference.md#embeddings) directly with your chunks.

## Errors

| Status | Cause |
|---|---|
| `400` | `routing_policy` combined with `model_profile`/`deployment`, or invalid base64 |
| `404` | Unknown model, saved schema, routing policy or run |
| `409` | A saved schema with that `document_type` already exists, or the model's deployment is not ready |
| `413` | File over 25 MB, or text over 1,000,000 characters |
| `415` | Unsupported file type, or content that does not match the extension |
| `422` | Neither `text` nor `content_b64` sent, or an invalid custom schema (the details list the field) |
| `503` | Schema store or job queue not configured on the server |

## Limits

- Files: PDF, PNG, JPEG, TIFF, TXT; 25 MB each (operator-configurable).
- Custom schemas: 40 fields per level, snake_case names.
- Extraction runs on CPU. Expect seconds per page for small models. For
  volume, queue jobs with `/v1/studio/extract` and keep at most 4 requests in
  flight per key.
