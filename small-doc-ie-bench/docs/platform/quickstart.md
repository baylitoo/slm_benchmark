# Quickstart

In about 15 minutes, you will get an API key, extract fields from a French
invoice, redact personal data from a customer message, and run a two-step
workflow. At the end, you will expose these calls as tools that a
frontier-model agent can delegate to.

**Prerequisites**

- [ ] A running ADBI AI Platform at `https://api.<your-domain>` (or
      `http://localhost:8080` locally; see [Getting started](../operations/getting-started.md))
- [ ] A Studio account that can create API keys
- [ ] At least one served model. These steps assume an extraction model named
      `nuextract3` and a small chat model named `lfm2.5-350m`. Run
      `GET /v1/models` to see your own model names, and substitute them below.
- [ ] `curl`, and Python 3.10+ with `pip install httpx openai`

## Step 1: Get an API key

1. In the Studio, open **Settings > API keys**.
2. Click **Create key**, label it `quickstart`, and copy the key. It is shown only once.
3. Export it:

```bash
export ADBI_API_KEY="docie_..."
export ADBI_URL="https://api.<your-domain>"
```

Check that the key works:

```bash
curl -s "$ADBI_URL/v1/models" -H "X-API-Key: $ADBI_API_KEY"
```

You should see `{"object": "list", "data": [{"id": "lfm2.5-350m", ...}, ...]}`.
A `401` means the key or the header name is wrong. See
[Authentication](api-auth.md).

## Step 2: Extract an invoice

Send a PDF and ask for the built-in `invoice` schema:

```bash
curl -s "$ADBI_URL/v1/extract/file" \
  -H "X-API-Key: $ADBI_API_KEY" \
  -F "file=@facture_FA-2024-0193.pdf" \
  -F "schema_name=invoice" \
  -F "model_profile=nuextract3" \
  -F "language=fr"
```

You should see an `ExtractionResponse` like this one:

```json
{
  "schema_name": "invoice",
  "model_profile": "nuextract3",
  "result": {
    "invoice_number": {"value": "FA-2024-0193", "confidence": 0.97, "evidence_ids": ["p1-b4"]},
    "vendor_name": {"value": "Atelier Durand SARL", "confidence": 0.95, "evidence_ids": ["p1-b1"]},
    "total_ttc": {"amount": "1440.00", "currency": "EUR", "confidence": 0.95, "evidence_ids": ["p1-b22"]}
  },
  "validation": {"valid": true, "errors": [], "warnings": []},
  "latency_ms": 8421
}
```

> **Tip**: If you get `202` with `"status": "loading"`, the model is starting.
> Wait `eta_seconds` and send the request again. To skip that wait for
> long documents, use the [job endpoint](documents.md#queue-an-extraction-job).

No PDF at hand? Send text instead:

```bash
curl -s "$ADBI_URL/v1/extract/text" \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"text": "FACTURE N° FA-2024-0193 — Atelier Durand SARL, TVA FR40303265045. Date : 31/03/2024. Total HT 1 200,00 EUR, TVA 20 % 240,00 EUR, Total TTC 1 440,00 EUR.", "schema_name": "invoice", "model_profile": "nuextract3", "language": "fr"}'
```

## Step 3: Redact personal data

Create a security proxy agent in front of the small chat model. In
`placeholder` mode, it replaces PII with placeholders before the model sees
the prompt:

```bash
curl -s "$ADBI_URL/v1/agents" \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"name": "pii-shield", "template": "proxy-security", "model_profile": "lfm2.5-350m", "options": {"mode": "placeholder"}}'
```

Send it a message that contains PII:

```bash
curl -s "$ADBI_URL/v1/agents/pii-shield/chat/completions" \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "pii-shield", "messages": [
        {"role": "system", "content": "Repeat the user message verbatim."},
        {"role": "user", "content": "Rappelez-moi au 06 12 34 56 78 ou écrivez à jean.dupont@exemple.fr."}]}'
```

You should see the masked text in the answer, plus a report that lists types
and counts, never the values:

```json
{
  "choices": [{"message": {"role": "assistant", "content": "Rappelez-moi au [PHONE_1] ou écrivez à [EMAIL_1]."}}],
  "docie_agent": {"agent": "pii-shield", "kind": "proxy_security",
    "pii": {"mode": "placeholder", "analyzer": "regex", "detected": 2,
            "entities": [{"type": "EMAIL", "count": 1}, {"type": "PHONE", "count": 1}],
            "placeholders": ["[EMAIL_1]", "[PHONE_1]"]}}
}
```

A small model may rephrase instead of repeating the message. The
`docie_agent.pii` report is exact either way. Set `"mode": "block"` to refuse
any request that contains PII (`400 pii_blocked`). For more, see
[AI Security](security.md).

## Step 4: Run a workflow

Create a two-step workflow agent. The first step lists the facts, and the
second writes a ticket from them:

```bash
curl -s "$ADBI_URL/v1/agents" \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"name": "mail-to-ticket", "kind": "workflow", "options": {"steps": [
        {"name": "facts", "model_profile": "lfm2.5-350m", "system_prompt": "List the facts in this email as bullet points: invoice number, amount, request."},
        {"name": "ticket", "model_profile": "lfm2.5-350m", "system_prompt": "Write a one-line support ticket title from these facts."}]}}'
```

Run it like any model:

```bash
curl -s "$ADBI_URL/v1/agents/mail-to-ticket/chat/completions" \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "mail-to-ticket", "messages": [{"role": "user", "content": "Bonjour, la facture FA-2024-0193 de 1 440 EUR est en double, merci d annuler la seconde."}]}'
```

The answer is the ticket title. `docie_agent.steps` shows what each step
produced. Scheduled workflows that include document steps are in progress;
see [Workflows](workflows.md).

## Step 5: Delegate from your agent

Expose the platform as tools so a frontier-model agent hands off the
high-volume work. The agent's own model decides *when* to call a tool. The
small models on your servers do the work, and the document never reaches the
frontier provider.

```python
import os
import httpx

adbi = httpx.Client(
    base_url=os.environ["ADBI_URL"],
    headers={"X-API-Key": os.environ["ADBI_API_KEY"]},
    timeout=httpx.Timeout(120.0, connect=10.0),
)


def extract_invoice(pdf_path: str) -> dict:
    """Extract invoice fields (number, vendor, dates, amounts, lines) from a PDF."""
    with open(pdf_path, "rb") as pdf:
        response = adbi.post(
            "/v1/extract/file",
            files={"file": (os.path.basename(pdf_path), pdf, "application/pdf")},
            data={"schema_name": "invoice", "model_profile": "nuextract3"},
        )
    response.raise_for_status()
    body = response.json()
    return {"fields": body["result"], "valid": body["validation"]["valid"]}


def pii_report(text: str) -> dict:
    """Count the personal data in a text (types and counts, no values)."""
    response = adbi.post(
        "/v1/agents/pii-shield/chat/completions",
        json={"model": "pii-shield", "messages": [{"role": "user", "content": text}], "max_tokens": 1},
    )
    response.raise_for_status()
    return response.json()["docie_agent"]["pii"]


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts for retrieval with an in-house embedding model."""
    response = adbi.post("/v1/embeddings", json={"model": "multilingual-e5-small", "input": texts})
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]
```

Register these functions as tools in your agent framework. Their docstrings
become the tool descriptions the frontier model reads.

## What you built

- **An API key** that works with every product, through `X-API-Key` or OpenAI's bearer header.
- **Structured extraction** that returns typed, evidence-linked fields and a validity flag.
- **PII masking** that runs before any model sees the text.
- **A workflow** that chains small-model steps server-side in one call.

## Next steps

- [Document Intelligence](documents.md): custom schemas, streaming, durable jobs.
- [Inference](inference.md): chat, embeddings, rerank, decisions, agents.
- [AI Security](security.md): block mode, GLiNER guard models, upcoming anonymize and guardrails APIs.
- [Authentication, limits and errors](api-auth.md): rate limits and retry rules.
