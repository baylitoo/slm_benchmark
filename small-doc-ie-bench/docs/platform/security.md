# AI Security

AI Security stops personal data from leaving your perimeter and stops unsafe
prompts from reaching your models. It detects emails, phone numbers, IBANs,
card numbers, national ids and IP addresses. It masks them with stable
placeholders, and it can refuse a request outright. Detection runs on your own
servers, with regular expressions or a GLiNER encoder model.

**Use it when** an agent is about to send customer text to any model, whether
that model is a small one on this platform or a frontier provider. Masking
`jean.dupont@exemple.fr` as `[EMAIL_1]` before the call keeps the raw value out
of provider logs. The placeholder still tells the model that an email was
there.

Python examples use the shared `client` from
[Authentication](api-auth.md#a-shared-client).

## Endpoints

| Method | Path | Purpose | Status |
|---|---|---|---|
| `POST` | `/v1/agents` | Create a security proxy agent (`template: "proxy-security"`) | Available |
| `POST` | `/v1/agents/{name}/chat/completions` | Chat through the proxy: PII masked, blocked or annotated before the model sees it | Available |
| `POST` | `/v1/security/pii/detect` | Return PII spans in text, with types and scores | In progress (#676) |
| `POST` | `/v1/security/anonymize` | Mask text with a chosen strategy; returns a vault token | In progress (#677) |
| `POST` | `/v1/security/deanonymize` | Restore masked text with its vault token | In progress (#677) |
| `POST` | `/v1/security/guardrails/check` | Prompt-injection and jailbreak verdicts | In progress (#678) |
| `GET` | `/v1/security/audit` | The log of every security decision (counts only, never raw values) | In progress (#679) |

## Detected entity types

| Type | Examples matched |
|---|---|
| `EMAIL` | `jean.dupont@exemple.fr` |
| `PHONE` | `06 12 34 56 78`, `+33 6 12 34 56 78`, `(555) 123-4567` |
| `IBAN` | `FR76 3000 6000 0112 3456 7890 189` |
| `CREDIT_CARD` | 13 to 19 digit card numbers, with or without separators |
| `NATIONAL_ID` | French NIR (15 digits), US SSN (`123-45-6789`) |
| `IP_ADDRESS` | `192.168.10.24` |

This is the built-in regex analyzer. If you set `guard_model` to a deployed
GLiNER encoder (for example `gliner-multi-pii`), the encoder replaces the regex
analyzer, with configurable labels and a confidence threshold.

## PII masking proxy agent

**Status: available**

A `proxy_security` agent sits in front of a model. For each request it:

1. Scans every message for PII.
2. Depending on `mode`:
   - `placeholder`: replaces each value with `[TYPE_n]` (`[EMAIL_1]`,
     `[PHONE_1]`). The same value gets the same placeholder throughout the
     request.
   - `block`: refuses the request with `400 pii_blocked` if any PII is found.
   - `detect`: forwards the request unchanged and reports what it found.
3. Forwards the request to the backing model and returns its completion, with
   a `docie_agent.pii` report attached.

### Create the agent

Operators usually do this in the Studio (**Agents > New > Security Proxy
Agent**). You can also use the API:

```bash
curl -s https://api.<your-domain>/v1/agents \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "name": "pii-shield",
    "template": "proxy-security",
    "model_profile": "lfm2.5-350m",
    "options": {"mode": "placeholder", "entities": ["EMAIL", "PHONE", "IBAN", "NATIONAL_ID"]}
  }'
```

| Option | Default | Notes |
|---|---|---|
| `mode` | `placeholder` | `placeholder`, `block` or `detect` |
| `entities` | all six types | Restrict detection to these types |
| `restore_pii` | `false` | Put the original values back into the model's answer before returning it |
| `guard_model` | none | An encoder deployment to use instead of the regex analyzer |
| `guard_labels`, `guard_threshold` | none | Labels and minimum confidence for `guard_model` |
| `guard_fallback` | none (fail closed) | `"regex"`: fall back to the regex analyzer if the guard model is down |
| `guard_tasks` | none | GLiNER2 guardrail presets: `prompt_safety`, `prompt_toxicity`, `jailbreak_detection`. In `block` mode, an unsafe verdict returns `400 unsafe_blocked` |

### Redact a message

```bash
curl -s https://api.<your-domain>/v1/agents/pii-shield/chat/completions \
  -H "Authorization: Bearer $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "pii-shield",
    "messages": [
      {"role": "system", "content": "Rewrite the customer message as a one-line ticket summary."},
      {"role": "user", "content": "Bonjour, je suis Jean Dupont (jean.dupont@exemple.fr, 06 12 34 56 78). Merci de rembourser sur FR76 3000 6000 0112 3456 7890 189."}
    ]
  }'
```

The model received the masked text. The response tells you what was masked,
by type and count, and never includes the raw values:

```json
{
  "choices": [{"index": 0, "message": {"role": "assistant",
    "content": "Demande de remboursement de [EMAIL_1] vers le compte [IBAN_1]; rappeler au [PHONE_1]."}}],
  "docie_agent": {
    "agent": "pii-shield",
    "kind": "proxy_security",
    "pii": {
      "mode": "placeholder",
      "analyzer": "regex",
      "detected": 3,
      "entities": [{"type": "EMAIL", "count": 1}, {"type": "IBAN", "count": 1}, {"type": "PHONE", "count": 1}],
      "placeholders": ["[EMAIL_1]", "[IBAN_1]", "[PHONE_1]"]
    }
  }
}
```

The regex analyzer does not detect names such as "Jean Dupont". To mask
people, organizations or addresses, set `guard_model` to a GLiNER deployment
and add those labels to `guard_labels`.

```python
import os
from openai import OpenAI

shield = OpenAI(base_url="https://api.<your-domain>/v1/agents/pii-shield", api_key=os.environ["ADBI_API_KEY"])
reply = shield.chat.completions.create(
    model="pii-shield",
    messages=[{"role": "user", "content": "Client: jean.dupont@exemple.fr, tél. 06 12 34 56 78"}],
)
report = reply.model_extra["docie_agent"]["pii"]
print(report["detected"], report["entities"])
```

### Pattern: mask before a frontier call

A `detect`-mode agent still forwards the original, unmasked messages to its
backing model; only the report tells you what it found. It is not a way to
detect PII without disclosing it to a model, and a model-free detection API is
not available yet (see [PII detection](#pii-detection)). To get masked text,
use a `placeholder`-mode agent backed by a tiny model whose system prompt is
"Repeat the user message verbatim." Only the masked messages reach that model;
send its output to your frontier model. When `POST /v1/security/anonymize`
(#677) ships, it will do this in one call, with no model involved.

## PII detection

**Status: in progress (#676)**

`POST /v1/security/pii/detect` will run the same regex analyzer and GLiNER
encoder guard on text you send and return spans (`type`, `start`, `end`,
`score`). You will be able to filter by entity type. Use it to locate PII
without masking it, for example to highlight it in a review UI.

## Anonymize and restore

**Status: in progress (#677)**

`POST /v1/security/anonymize` will mask text with one of these strategies:
`placeholder`, `mask`, `redact`, `hash` or `pseudonymize`. It will return a
short-lived vault token. `POST /v1/security/deanonymize` will take the model's
answer and that token, and put the original values back. Agents will be able
to send anonymized text to any provider and restore the answer locally.

## Guardrails

**Status: in progress (#678)**

`POST /v1/security/guardrails/check` will return verdicts on prompt injection,
jailbreak attempts and unsafe content. It will combine a heuristic baseline
with an encoder classifier when one is deployed, with configurable thresholds.
Today, `guard_tasks` on a proxy agent with a GLiNER2 guardrail model covers
part of this.

## Audit log

**Status: in progress (#679)**

`GET /v1/security/audit` will list every security decision (detect, anonymize,
guardrail) with the API key, entity counts and latency. Raw values are never
recorded. Today, proxy agents expose per-type detection counts as Prometheus
metrics on `/metrics`.

## Errors

| Status | `type` | Cause |
|---|---|---|
| `400` | `pii_blocked` | `block` mode found personal data; the message lists types and counts |
| `400` | `unsafe_blocked` | `block` mode with `guard_tasks` flagged the prompt |
| `404` | `model_not_found` | No agent with that name |
| `422` | none | Invalid agent configuration on create (name must match `^[a-z0-9][a-z0-9._-]{0,62}$`) |
| `500` | `invalid_agent_config` | The saved agent has an invalid `mode` or `entities` |
| `502` | `guard_unavailable` | `guard_model` unreachable and no `guard_fallback`; the proxy fails closed |

## Limits

- The regex analyzer finds structured identifiers only. Use a GLiNER
  `guard_model` for names, addresses and free-form identifiers.
- Masking applies to message text. Images in `image_url` parts are not scanned.
- With `restore_pii` on, the raw values are restored only in the response to
  your caller. They are never sent to the model.
