# Inference

Inference is the shared core of the platform. It exposes the small models that
run on your servers through an **OpenAI-compatible API**. Any OpenAI SDK, or
any agent framework that speaks OpenAI, can use them by changing `base_url`.

**Use it when** an agent or service needs a cheap, private model call:
classifying a ticket, rewriting a field, answering from a short context,
embedding text for retrieval, or reranking search results. Keep the frontier
model for planning and hard reasoning, and send the volume here.

**Status: available**

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/models` | List routable model ids: configured profiles and live deployments |
| `POST` | `/v1/chat/completions` | Chat completion, with streaming, vision input and JSON output |
| `POST` | `/v1/embeddings` | Dense vectors from an embedding deployment |
| `POST` | `/v1/rerank` | Score documents against a query with a reranker deployment |
| `POST` | `/v1/systemone` | Typed decisions (choice, score, true/false) with probabilities from a decision model |
| `GET` | `/v1/agents/models` | List enabled agents as OpenAI models |
| `POST` | `/v1/agents/chat/completions` | Call an agent; the `model` field holds the agent name |
| `GET` | `/v1/agents/{name}/models` | Single-agent model list, so `base_url=/v1/agents/{name}` works |
| `POST` | `/v1/agents/{name}/chat/completions` | Call one agent with a per-agent base URL |

All of these accept `X-API-Key` or `Authorization: Bearer`. See
[Authentication](api-auth.md).

## Pick a model

```bash
curl -s https://api.<your-domain>/v1/models -H "X-API-Key: $ADBI_API_KEY"
```

```json
{"object": "list", "data": [
  {"id": "lfm2.5-350m", "object": "model", "created": 0, "owned_by": "docie"},
  {"id": "nuextract3", "object": "model", "created": 0, "owned_by": "docie"}
]}
```

Any `id` in this list is a valid `model` value. Ids are model profiles or the
names of live deployments, set by your operator in the Studio.

## Chat completions

**Status: available**

The body follows OpenAI's chat completions format. `stream: true` returns
OpenAI server-sent events. `response_format` (`json_object` or `json_schema`)
constrains the output on runtimes that support it.

```bash
curl -s https://api.<your-domain>/v1/chat/completions \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "lfm2.5-350m",
    "messages": [
      {"role": "system", "content": "Classify the email as one of: invoice, quote, complaint, other. Answer with the label only."},
      {"role": "user", "content": "Bonjour, veuillez trouver ci-joint la facture FA-2024-0193 pour la prestation de mars."}
    ],
    "temperature": 0
  }'
```

```python
import os
from openai import OpenAI

llm = OpenAI(base_url="https://api.<your-domain>/v1", api_key=os.environ["ADBI_API_KEY"])
reply = llm.chat.completions.create(
    model="lfm2.5-350m",
    messages=[
        {"role": "system", "content": "Classify the email as one of: invoice, quote, complaint, other. Answer with the label only."},
        {"role": "user", "content": "Bonjour, veuillez trouver ci-joint la facture FA-2024-0193 pour la prestation de mars."},
    ],
    temperature=0,
)
print(reply.choices[0].message.content)  # invoice
```

The OpenAI SDK raises on HTTP errors, but treats a `202` loading response as a
success with an unexpected body. On the first call after a deployment has been
idle, use `httpx` with the retry helper in
[Authentication](api-auth.md#202-accepted-the-model-is-loading), or send a warm-up request.

## Embeddings

**Status: available**

`input` is a string or a list of strings. The response is OpenAI's embeddings
object. The vectors are computed on your server, so the source text never goes
to an external embedding API.

```bash
curl -s https://api.<your-domain>/v1/embeddings \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "multilingual-e5-small", "input": ["Conditions de paiement : 30 jours fin de mois", "Pénalités de retard : 3 fois le taux légal"]}'
```

```python
response = client.post(
    "/v1/embeddings",
    json={"model": "multilingual-e5-small", "input": ["Conditions de paiement : 30 jours fin de mois"]},
)
response.raise_for_status()
vector = response.json()["data"][0]["embedding"]
```

`model` must be an embedding deployment (a llama-server started with
`--embedding`, or the dense-embedding runtime). Other model types return an
error whose message suggests checking the deployment type.

## Rerank

**Status: available**

Body: `model` (a reranker deployment), `query`, `documents` (a non-empty list
of strings), and an optional `top_n`. Both GGUF rerankers and multi-vector
(ColBERT-style) deployments answer the same request.

```bash
curl -s https://api.<your-domain>/v1/rerank \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3",
    "query": "délai de paiement",
    "documents": ["Paiement à 30 jours fin de mois.", "Livraison sous 5 jours ouvrés.", "Escompte de 2 % pour paiement anticipé."],
    "top_n": 2
  }'
```

```python
ranked = client.post("/v1/rerank", json={
    "model": "bge-reranker-v2-m3",
    "query": "délai de paiement",
    "documents": ["Paiement à 30 jours fin de mois.", "Livraison sous 5 jours ouvrés."],
}).json()
```

## Decisions (`/v1/systemone`)

**Status: available**

Ask typed questions about a state and get back answers with a probability for
each option and a confidence. This is a cheap, calibrated classifier for
routing and triage. It needs a `decision` or `decision_vl` deployment: a GGUF
with decision metadata on a llama-server build that supports `/systemone`.

| Field | Type | Notes |
|---|---|---|
| `model` | string | A decision deployment |
| `state` | any | The thing being judged; may be omitted if `images` or `files` are sent |
| `questions` | object | `{id: {type, instructions, criteria}}`. `type` is `choice` (`criteria` = `{option: description}`), `score` (`criteria` = levels, lowest first) or `noul` (a true/false question) |
| `images`, `files` | list | Optional data URLs |

```bash
curl -s https://api.<your-domain>/v1/systemone \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "lfm2-d1",
    "state": "Client: la facture FA-2024-0193 est en double, merci d annuler la seconde.",
    "questions": {
      "intent": {"type": "choice", "instructions": "What does the customer want?", "criteria": {"cancel_invoice": "wants an invoice cancelled", "payment_question": "asks about a payment", "other": null}},
      "urgent": {"type": "noul", "instructions": "Is this urgent?"}
    }
  }'
```

## Agents

**Status: available**

An agent is a saved configuration: a backing model plus a behavior. Each
enabled agent appears as an OpenAI model id. Operators create agents in the
Studio (**Agents**) or with `POST /v1/agents`. Callers use them like any other
model.

| Agent kind | What it does |
|---|---|
| `proxy_security` | Masks or blocks personal data before the prompt reaches the model. See [AI Security](security.md#pii-masking-proxy-agent) |
| `ocr` | Accepts a document as an `image_url` data URI and returns its OCR text, or structured JSON when an extractor and schema are set |
| `custom` | A system prompt plus a backing model, with optional MCP tools |
| `workflow` | A fixed sequence of steps with optional routing. See [Workflows](workflows.md#agent-workflows) |

Point the SDK at `/v1/agents` and select the agent with `model`:

```python
agents = OpenAI(base_url="https://api.<your-domain>/v1/agents", api_key=os.environ["ADBI_API_KEY"])
reply = agents.chat.completions.create(
    model="support-triage",
    messages=[{"role": "user", "content": "Ma facture FA-2024-0193 est en double."}],
)
print(reply.choices[0].message.content)
print(reply.model_extra.get("docie_agent"))  # what the agent did: masking report, steps, routing
```

To point a client at one agent, use `base_url=https://api.<your-domain>/v1/agents/support-triage`.
This only selects the agent. It is not an access boundary: the same API key
still works against every other agent and the agent management endpoints.

Every agent completion carries an extra `docie_agent` object. It reports what
the agent did, for example the PII entity counts, the steps of a workflow or
the routing audit of an extraction. The PII report (`docie_agent.pii`) holds
entity types, counts and placeholders only, never raw values. Other parts can
carry content: a workflow's `steps[].content` is each step's model answer
verbatim, so handle a workflow trace as sensitive as the response itself.

### OCR agent: read a scanned page

```python
import base64

page = base64.b64encode(open("facture_scan.png", "rb").read()).decode()
reply = agents.chat.completions.create(
    model="ocr-agent",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page}"}},
    ]}],
)
print(reply.choices[0].message.content)
```

The OCR agent reads `image_url` content parts only. OpenAI's `file` /
`file_data` content parts return `400`. For PDFs, use
[Document Intelligence](documents.md) instead.

## Errors

These endpoints return OpenAI-shaped errors (`{"error": {"message", "type", "code"}}`).

| Status | `type` | Cause |
|---|---|---|
| `400` | `invalid_request_error` | Missing `model`, `input`, `query`, `documents` or `questions`; invalid JSON |
| `400` | `pii_blocked`, `unsafe_blocked` | A `proxy_security` agent in `block` mode refused the prompt |
| `404` | `model_not_found` | The agent or model name is not configured |
| `202` | none | The model is loading; retry after `eta_seconds` |
| `429` | none | Rate or concurrency limit; see [limits](api-auth.md#rate-limits) |

## Limits

- Concurrency per key: 4 in-flight requests by default. Fan out with a bounded pool.
- The model's own context window applies. Check the deployment in the Studio.
- Throughput depends on the server's CPU and memory. Small models (350M to 3B
  parameters) are the intended workload.
