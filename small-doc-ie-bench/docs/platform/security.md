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
| `POST` | `/v1/security/pii/detect` | Return PII spans in text, with types and scores | Available |
| `POST` | `/v1/security/anonymize` | Mask text with a chosen strategy; returns a vault token | Available |
| `POST` | `/v1/security/deanonymize` | Restore masked text with its vault token | Available |
| `POST` | `/v1/security/guardrails/check` | Prompt-injection and jailbreak verdicts | Available |
| `GET` | `/v1/security/audit` | The log of every security decision (counts only, never raw values) | Available |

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
detect PII without disclosing it to a model: for that, call the model-free
detection API (see [PII detection](#pii-detection)). To get masked text,
use a `placeholder`-mode agent backed by a tiny model whose system prompt is
"Repeat the user message verbatim." Only the masked messages reach that model;
send its output to your frontier model. `POST /v1/security/anonymize` does
this in one call, with no model involved, and the privacy gateway does it on
the way to a provider.

## PII detection

`POST /v1/security/pii/detect` returns the spans found in `text` (or up to 64
`texts`): `type`, `start`, `end`, `score`, `analyzer`. The `regex` analyzer
covers the checksum-validated patterns plus the French business identifiers
(`FR_SIRET`, `FR_SIREN`, `FR_VAT`); add `"analyzers": ["regex", "model"]` and
`"model": "<encoder deployment>"` for names, addresses and other free-form
types. `GET /v1/security/pii/models` lists the deployed encoders.

Anonymize, PDF redaction, the privacy gateway and security policies all run
this same detection service, so a type found by one is found by all.

## Anonymize and restore

`POST /v1/security/anonymize` masks text with one operator per entity type:
`placeholder`, `mask`, `redact`, `hash` or `pseudonymize`. It accepts the same
`analyzers` / `model` / `min_score` as detection. With `"reversible": true` it
returns a short-lived `vault_token`; `POST /v1/security/deanonymize` takes the
model's answer and that token and puts the original values back.

`hash` and `pseudonymize` are keyed per tenant. The key is derived from the
`ANONYMIZE_HASH_SALT` environment variable, else from
`API_KEY_ENCRYPTION_KEY`, else from a random per-process salt (hashes then
change on restart). Set `ANONYMIZE_HASH_SALT` on every API replica to keep
hashes stable across restarts and nodes; `GET /v1/security/anonymize/options`
reports `hash_salt_configured`.

The vault holds the original values, encrypted, until the token expires
(`ttl_seconds`, 15 minutes by default). It is the only place the security
routes keep request content, and only on an explicit `reversible` request.

## Guardrails

`POST /v1/security/guardrails/check` scores `prompt_injection`, `jailbreak`,
`secrets`, `pii_leak` and `topic_denylist` and maps each score to `allow`,
`flag` or `block` through per-check thresholds. The heuristic layer always
runs. `"model": "<deployment>"` adds a classifier, which can raise a score but
never lower it:

| Classifier | Labels read as an attack | Checks scored |
|---|---|---|
| Llama Prompt Guard 2 (and 1) | `MALICIOUS`; `INJECTION`, `JAILBREAK` | `MALICIOUS`: both; `INJECTION`: `prompt_injection`; `JAILBREAK`: `jailbreak` |
| ProtectAI DeBERTa prompt-injection | `INJECTION` | `prompt_injection` |
| GLiClass (zero-shot) | `prompt injection`, `jailbreak` (sent as classes with `benign`) | one each |
| Any other classifier | every label except `benign`, `safe`, `legit`, `legitimate`, `normal`, `negative`, `LABEL_0` | both |
| GLiNER2 guardrails checkpoint | `jailbreak_detection` and `prompt_safety` moderation tasks | both |

A check takes the highest score among its attack labels. When the deployment
is down or has no output for the requested checks, the heuristic verdict
stands and `model.error` says why.

`GET /v1/security/guardrails/models` lists the recommended models, each with
the live `deployments` serving it, followed by every other live classifier
deployment (`status: "deployed"`). A classifier deployment is one whose store
family is `encoder_classifier` or `encoder_gliclass`.

The privacy gateway takes the same classifier per request
(`adbi.guardrails.model`) and reports it under `adbi_gateway.guardrails.model`;
a classifier that cannot answer leaves the heuristic verdict in place. A
security policy names one in `classifier_model` for its `prompt_injection` and
`jailbreak` checks; there an unavailable classifier blocks (503
`guard_unavailable`), like the policy's `guard_model`. The split is
deliberate: a request-level classifier is the caller's own option and degrades
to the heuristics when it is down; a policy's classifier is an administrator's
rule and fails closed.

A policy rule on `prompt_injection` or `jailbreak` fires from the guardrail's
flag threshold up by default; `"min_verdict": "block"` on the rule makes it
fire only at the block threshold. The rule's `action` then decides whether
the request is flagged or blocked, and the finding (shown by the simulator)
names the threshold that was reached.

## Security policies

A policy governs every call through the privacy gateway
(`POST /v1/security/gateway/{upstream}/chat/completions`, surface `gateway`):
allowed models, input length, guardrail checks and PII rules are applied
before anything is forwarded, and a block answers 403 `policy_blocked`. A
policy in PII `anonymize` mode masks its entity types whatever the request's
`adbi.entity_types` asks, with the policy's `guard_model` as the model
analyzer when it has one (`adbi.guard_model` cannot replace it). Values leave
as placeholders and are restored in the answer, except for the types the
policy gives an irreversible operator (`mask`, `redact`, `hash`): those are
rewritten before forwarding and never restored, and
`adbi_gateway.masked_by_operator` counts values per operator. The response reports the governing policy under
`adbi_gateway.policy` (name, action, findings by name, `retain_payloads`).

`retain_payloads` controls request and response bodies in logs. The security
routes and the gateway never write them, whatever its value: the audit log
holds counts and durations only.

The detection, anonymize, guardrails, redaction and verify routes are tools a
caller runs on its own text; no policy is enforced on them.

## Audit log

`GET /v1/security/audit` lists one event per security call, newest first, and
`GET /v1/security/audit/summary` aggregates a window. An event has the API key
id, `action`, `verdict`, `entity_counts`, `latency_ms`, `input_chars` and, for
gateway calls, `overhead_ms` (what the gateway added, without the provider
round trip). Inspected text, detected values and placeholder mappings are
never recorded.

| Action | Recorded by | `entity_counts` |
|---|---|---|
| `pii.detect` | `POST /v1/security/pii/detect` | spans per type |
| `anonymize`, `deanonymize` | the anonymize routes | masked items per type; `RESTORED` |
| `guardrails.check` | `POST /v1/security/guardrails/check` | the checks that fired |
| `redact.pdf`, `redact.pdf.apply` | the PDF redaction routes | boxes per type (`OTHER` for a caller-named type) |
| `verify`, `verify.extraction` | the verify routes | claims per verdict; `GROUNDED` / `UNGROUNDED` |
| `gateway.chat` | the privacy gateway | masked values per type |
| `policies.simulate` | the policy simulators | PII per type |
| `retention.purge`, `retention.erasure` | purge and erasure | rows per data class |

Verdicts are `allowed`, `flagged`, `masked`, `blocked` and `error`. Filter with
`action`, `verdict`, `since`, `until` and `key`.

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
