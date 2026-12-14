# Workflows

Workflows chain platform capabilities into one call or one scheduled job. A
workflow might parse a document, mask its PII, extract fields and post the
result to a webhook. Each step is small and narrow, so small models handle it
reliably, and the whole pipeline runs on your servers.

**Use it when** an agent keeps issuing the same sequence of subtasks. Define
the sequence once, then the agent makes one call (or none, if it runs on a
schedule). This means fewer round trips, a single audit trail, and the
frontier model never sees the intermediate data.

Python examples use the shared `client` from
[Authentication](api-auth.md#a-shared-client).

## Endpoints

| Method | Path | Purpose | Status |
|---|---|---|---|
| `POST` | `/v1/agents` | Create a `workflow` agent: an ordered chain of model steps with routing | Available |
| `POST` | `/v1/agents/{name}/chat/completions` | Run a workflow agent synchronously | Available |
| `GET` `POST` | `/v1/workflows` | List or create workflow definitions | In progress (#680) |
| `GET` `PUT` `DELETE` | `/v1/workflows/{name}` | Read, update or delete a definition | In progress (#680) |
| `POST` | `/v1/workflows/{name}/runs` | Start a run | In progress (#681) |
| `GET` | `/v1/workflows/runs` | Run history | In progress (#681) |
| `GET` | `/v1/workflows/runs/{id}` | One run with its per-step results | In progress (#681) |
| `GET` `POST` | `/v1/workflows/schedules` | List or create cron schedules | In progress (#682) |

## Agent workflows

**Status: available**

A `workflow` agent runs a fixed sequence of chat steps server-side, in one
request:

- The first step receives the caller's messages.
- Each later step receives the previous step's answer as its user message.
- A step with `route` acts as a classifier. Its answer is not passed on. The
  router lowercases the answer and checks each route label, in the order the
  labels are listed, to see whether the label appears in it. Execution jumps
  to the named step for the first match. The jumped-to step receives the
  content the classifier received. If nothing matches and there is no
  `default`, the request fails with `502 workflow_unroutable`.
- After a step runs, execution continues with the **next step in the list**,
  including after a routed jump. There is no "stop here" marker. For a branch
  to end the workflow, put that branch's step last.
- A step can reference a saved agent (`{"agent": "support-writer"}`) instead
  of defining a model inline. The step uses that agent's `model_profile`,
  `system_prompt` and MCP tools, so changes to the agent apply to every
  workflow that uses it. Only that configuration is borrowed: referencing a
  `proxy_security` or `ocr` agent does **not** run its masking or OCR.
- The last step's answer is the response. `docie_agent.steps` traces every
  step (`name`, `model_profile`, `content`, `routed_to`).

### Create a ticket workflow

This workflow pulls the facts out of a customer email, then writes a ticket
from them:

```bash
curl -s https://api.<your-domain>/v1/agents \
  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "name": "mail-to-ticket",
    "kind": "workflow",
    "options": {
      "steps": [
        {"name": "facts", "model_profile": "lfm2.5-350m",
         "system_prompt": "List the facts in this email as bullet points: invoice number, amount, what the customer asks."},
        {"name": "ticket", "model_profile": "lfm2.5-350m",
         "system_prompt": "Write a one-line support ticket title from these facts."}
      ]
    }
  }'
```

To branch, add a classifier step with a route and place the branch that should
end the workflow last:

```json
{"name": "triage", "model_profile": "lfm2.5-350m",
 "system_prompt": "Answer with one word: complaint or request.",
 "route": {"routes": {"complaint": "escalate"}, "default": "facts"}}
```

If `triage` is the first step and `escalate` is the last, a complaint runs
`triage → escalate`, and anything else runs `triage → facts → ticket →
escalate`. To keep the second path from reaching `escalate`, give each path
its own workflow agent and let the caller choose. Workflow steps do not mask
PII. To mask it, send the text through a
[security proxy agent](security.md#pii-masking-proxy-agent) first.

### Run it

```python
import os
from openai import OpenAI

agents = OpenAI(base_url="https://api.<your-domain>/v1/agents", api_key=os.environ["ADBI_API_KEY"])
reply = agents.chat.completions.create(
    model="mail-to-ticket",
    messages=[{"role": "user", "content": "Bonjour, la facture FA-2024-0193 de 1 440 EUR est en double, merci d'annuler la seconde."}],
)
print(reply.choices[0].message.content)
for step in reply.model_extra["docie_agent"]["steps"]:
    print(step["name"], "->", step["routed_to"] or step["content"])
```

Workflow agents chain **chat** steps. To run document steps (parse, extract,
anonymize) or to schedule runs, use the workflow API below once it ships.

## Workflow definitions

**Status: in progress (#680)**

A workflow definition is a `WorkflowSpec`. The definitions API, the executor
and the scheduler share this contract, so its shape is fixed even though the
endpoints are still in progress:

| Field | Rules |
|---|---|
| `name` | `^[a-z][a-z0-9-]{0,62}$` |
| `description` | Free text |
| `steps` | At least one `StepSpec` |
| `steps[].id` | `^[a-z][a-z0-9_]{0,39}$`; referenced by later steps |
| `steps[].kind` | See the table below |
| `steps[].params` | Kind-specific parameters. String params can reference an earlier step's output with `{{steps.<id>.output}}` |

| Step `kind` | Runs |
|---|---|
| `parse` | `POST /v1/documents/parse` |
| `chunk` | `POST /v1/documents/chunk` |
| `embed` | `POST /v1/documents/embed` |
| `extract` | Structured extraction, same semantics as `/v1/studio/extract` |
| `pii_detect` | `POST /v1/security/pii/detect` |
| `anonymize` | `POST /v1/security/anonymize` |
| `guardrails` | `POST /v1/security/guardrails/check` |
| `chat` | `/v1/chat/completions` on a deployment |
| `agent` | `/v1/agents/{name}` |
| `http` | An outbound webhook |

Planned example: extract an invoice with PII masked and post it to an ERP
webhook.

```json
{
  "name": "invoice-intake",
  "description": "Parse, mask and extract supplier invoices, then post to the ERP.",
  "steps": [
    {"id": "parse", "kind": "parse", "params": {"strategy": "pdf_text"}},
    {"id": "mask", "kind": "anonymize", "params": {"text": "{{steps.parse.output}}", "strategy": "placeholder"}},
    {"id": "fields", "kind": "extract", "params": {"text": "{{steps.mask.output}}", "schema_name": "invoice", "deployment": "nuextract3"}},
    {"id": "notify", "kind": "http", "params": {"url": "https://erp.<your-domain>/hooks/invoices", "body": "{{steps.fields.output}}"}}
  ]
}
```

The per-kind `params` keys shown here are illustrative. The definitions API
(#680) will validate them.

## Runs

**Status: in progress (#681)**

`POST /v1/workflows/{name}/runs` will start a run with a JSON `input` and
return its id. A durable job executes the steps in order and records a result
per step. Runs move through `queued`, `running`, then `succeeded`, `failed` or
`cancelled`.

The run record shape is fixed by the shared contract:

```json
{
  "id": "run_01JF3M...",
  "workflow": "invoice-intake",
  "status": "succeeded",
  "trigger": "api",
  "input": {"document_url": "s3://inbox/facture_FA-2024-0193.pdf"},
  "steps": [
    {"id": "parse", "status": "succeeded", "output": "...", "error": null, "started_at": "2026-12-14T09:00:01Z", "finished_at": "2026-12-14T09:00:03Z"},
    {"id": "mask", "status": "succeeded", "output": "...", "error": null, "started_at": "...", "finished_at": "..."}
  ],
  "created_at": "2026-12-14T09:00:00Z",
  "finished_at": "2026-12-14T09:00:14Z"
}
```

`trigger` is `manual` (the Studio), `api` or `schedule`.

## Schedules

**Status: in progress (#682)**

A schedule will hold a cron expression, a timezone, a workflow name, an
`input` and an `enabled` flag. A periodic tick will start a run for each
schedule that is due, recorded with `trigger: "schedule"`. Typical use: run
`invoice-intake` on the scanner inbox every 15 minutes during business hours.

## Errors

| Status | Cause |
|---|---|
| `404` `model_not_found` | Unknown workflow agent name |
| `500` `invalid_agent_config` | A step references an unknown agent, or routes to a step name that does not exist |
| `502` `workflow_unroutable` | A routing step's answer matched no route and there is no `default` |
| `502` `workflow_budget_exhausted` | More than 16 step executions in one request (a routing loop or agent-reference cycle) |
| `422` | Invalid agent or workflow definition (name pattern, empty `steps`) |
| `502` | A step's model or tool server could not be reached |

## Limits

- Agent workflows execute at most 16 steps per request. This budget stops
  routing loops and agent-reference cycles.
- Each step makes one model call, so latency adds up. Keep steps narrow and
  use the smallest model that answers each step reliably.
