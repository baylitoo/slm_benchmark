---
orphan: true
---

# ADBI AI Platform

The ADBI AI Platform is a model provider you run yourself. It serves small
language, vision and encoder models on your own servers. Agents and
applications call it through one authenticated HTTP API for OCR, extraction,
classification, PII masking, embeddings and reranking.

The platform is built for **delegation**. A frontier-model agent should handle
planning and reasoning. Simple, high-volume subtasks, such as reading an
invoice, masking a phone number or embedding a thousand chunks, cost a fraction
as much on a small model that runs on your servers. The documents also stay on
infrastructure you control instead of going to a third-party provider.

```{mermaid}
flowchart LR
    A[Frontier-model agent<br/>plans and reasons] -- "OCR / extract / classify" --> P[ADBI AI Platform]
    A -- "mask PII / guardrails" --> P
    A -- "embed / rerank" --> P
    P --> M[(Small models on your servers)]
```

## Products

All products share one inference core, one API key and one base URL.

| Product | What it does | API prefix | Status |
|---|---|---|---|
| [Inference](inference.md) | OpenAI-compatible chat, embeddings, rerank and decision models, plus configurable agents | `/v1` | Available |
| [Document Intelligence](documents.md) | Structured extraction from PDFs, scans and text, now; parse, chunk and embed endpoints are in progress | `/v1/extract`, `/v1/documents` | Extraction available; parse, chunk and embed in progress |
| [AI Security](security.md) | PII detection and masking, guardrails, audit | `/v1/agents`, `/v1/security` | PII masking proxy available; standalone endpoints in progress |
| [Workflows](workflows.md) | Multi-step pipelines, schedules and run history | `/v1/agents`, `/v1/workflows` | Agent workflows available; workflow API in progress |

`GET /v1/platform/products` returns this manifest as JSON.

## Start here

1. [Quickstart](quickstart.md): get a key, then run your first extraction, PII redaction and workflow.
2. [Authentication and errors](api-auth.md): headers, rate limits and error shapes that every endpoint shares.
3. The product page for the capability you need.

## Conventions used in these pages

- `https://api.<your-domain>` stands for your deployment's public API URL.
  Replace it with your own. A local stack listens on `http://localhost:8080`.
- `$ADBI_API_KEY` holds a key issued in the Studio. See [Authentication](api-auth.md).
- Model names such as `lfm2.5-350m`, `nuextract3` and `gliner-multi-pii` are
  examples. `GET /v1/models` lists the models your deployment actually serves.
- Each section is marked **Status: available** if its endpoint ships on the
  current branch, or **Status: in progress (#n)** if it is planned and tracked
  by that issue. Request and response shapes for in-progress endpoints follow
  the issue and can change before release.

```{toctree}
:hidden:
:maxdepth: 1

quickstart
api-auth
inference
documents
security
workflows
```
