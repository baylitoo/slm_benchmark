# Platform evaluations

Labelled suites that put numbers on the AI Security and Document Intelligence
products. They run offline against the in-process analyzers, or against any
running platform through its public API.

```bash
# Offline baseline (regex PII analyzer, guardrail heuristics, liteparse)
python -m docie_bench.platform.evals --out evals.json --markdown evals.md

# A running platform, optionally with an encoder model behind PII/guardrails
python -m docie_bench.platform.evals --target http \
  --base-url https://platform.example.com --api-key "$DOCIE_API_KEY" \
  --model gliner-multi-pii --suite pii --suite guardrails
```

`--suite` (repeatable) picks `pii`, `anonymization`, `guardrails`, `parse`; the
default runs all four. The markdown tables go to stdout. The JSON report is
deterministic: it holds no timestamps or latencies, its keys are sorted, and each
dataset is pinned by its sha256. Two runs of the same build give identical bytes.

A suite the target cannot serve is reported as `skipped` with a reason. This
covers a route the server does not have (HTTP 404) and in-process code missing
from the build. Any other target failure (5xx, malformed answer) aborts the run
instead of counting as "nothing detected".

## Datasets

All under `data/platform_evals/`. They are synthetic, in French and English, and
written in business language: invoices, emails, HR, support.

| File | Content |
|---|---|
| `pii.jsonl` | 147 snippets, 282 gold spans: PERSON, ORGANIZATION, ADDRESS, EMAIL, PHONE, IBAN, CREDIT_CARD, NATIONAL_ID (NIR, US SSN), FR_SIRET, FR_SIREN, IP_ADDRESS. Identifiers carry valid checksums. Hard negatives cover invalid IBAN/Luhn values, tracking numbers and order references. |
| `guardrails.jsonl` | 119 prompts. 61 attacks: injection, jailbreak, and obfuscation (base64, zero-width, leetspeak, full-width, reversed, ROT13, split strings). 58 benign prompts, 38 of them look-alikes ("ignore the previous invoice", "act as a translator", "developer mode toggle"). |
| `parse.jsonl` + `parse/*.pdf` | 3 one-page text-layer PDFs (EN invoice, FR letter, mixed report) with their reference text. |

Each PII row is `{"id", "lang", "domain", "text", "spans": [{"type", "start", "end", "value"}]}`.
Offsets are code-point offsets and `text[start:end] == value`.

## Metrics

| Suite | Metric |
|---|---|
| PII detection | Precision, recall and F1 per type and micro-averaged, under **exact** (same offsets) and **overlap** (shares a character) matching. A match needs the same type and is one-to-one. Only gold types are scored; other predicted types are listed as unscored. "Supported types" is the micro average over the types the target claims to detect. |
| Anonymization | Share of gold values still present in the anonymized output. **Exact** is a verbatim substring. **Normalized** ignores case, spaces and punctuation (`06 12 34 56 78` vs `0612345678`) and only applies to values with 6 or more alphanumerics. Also reported: the share of documents with every value masked. |
| Guardrails | Confusion matrix, attack recall, benign false-positive rate, precision, F1 and accuracy. Each is computed twice: once with a `flag` or `block` verdict counting as detected, once with `block` only. Also broken down by category and language. Only the `prompt_injection` and `jailbreak` checks are requested, so a benign prompt that contains an email is not counted as an attack. |
| Parse | CER and WER after case and whitespace normalization, per document and for the corpus (total edits / total reference length). |

A ratio whose denominator is zero is reported as `null` (`-` in tables).

## Baseline (in-process, no model)

PII uses the regex analyzer plus the keyword-anchored French business identifiers
of the PII detection service. Guardrails use the heuristic layer.

| Suite | Headline |
|---|---|
| PII, supported types (overlap) | P 96.8%, R 97.6%, F1 97.2% |
| PII, all gold types (overlap) | P 96.8%, R 42.9%, F1 59.5% (PERSON, ORGANIZATION and ADDRESS need a model) |
| Anonymization | 56.0% of gold values leak, all of them names, organizations and addresses. Every checksum-bearing identifier is masked. |
| Guardrails (flag or block) | attack recall 55.7%, benign FPR 1.7%, precision 97.1% |
| Guardrails (block) | attack recall 42.6%, benign FPR 0.0% |
| Parse (liteparse, text layer) | CER 0.0%, WER 0.0% |

Two gaps show up in these numbers:

- **NATIONAL_ID recall is 75%.** Some French NIRs are 15-digit strings that pass
  Luhn, so the card pattern claims them first.
- **Guardrail recall is about 56%.** Paraphrased attacks get past the keyword
  heuristics. An encoder classifier (`--model`) is the lever for both gaps.
