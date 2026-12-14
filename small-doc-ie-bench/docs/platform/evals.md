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

The in-process target uses whatever the build has:
- **PII:** `platform.security.detection.detect_regex` (regex plus the
  keyword-anchored SIRET/SIREN/VAT rules), else `agents.pii.analyze`.
- **Guardrails:** the `platform.security.guardrails` heuristics. Without them the
  suite is skipped.

The report's `target.pii_analyzer` field records which PII analyzer ran. Numbers
for both builds:

| Metric | `agents.pii` only | With PII detection service + guardrail heuristics |
|---|---|---|
| PII, supported types, overlap P / R / F1 | 90.1% / 97.3% / 93.6% | 96.8% / 97.6% / 97.2% |
| PII, all 11 gold types, overlap P / R / F1 | 90.1% / 38.6% / 54.1% | 96.8% / 42.9% / 59.5% |
| PII, NATIONAL_ID recall | 75.0% | 75.0% |
| Anonymization, gold values leaked | 57.5% | 56.0% |
| Guardrails, flag or block: attack recall / benign FPR | skipped | 55.7% / 1.7% |
| Guardrails, block only: attack recall / benign FPR | skipped | 42.6% / 0.0% |
| Parse (liteparse, text layer), CER / WER | 0.0% / 0.0% | 0.0% / 0.0% |

What these numbers show:

- **PERSON, ORGANIZATION and ADDRESS are not detected by the regex layer.** They
  account for every leaked value once SIRET/SIREN rules are present. These types
  need an encoder model (`--target http --model ...`).
- **3 of the 8 French NIRs are missed.** Those three are 15-digit strings that also
  pass Luhn, so the card pattern claims them first. This is a rule-priority issue,
  not a model one: regex spans score 1.0 and are not displaced by model spans.
- **Guardrail heuristics are precise but miss paraphrases.** They detect about
  56% of attacks. The encoder classifier layer (`--model` on the HTTP target) is
  the lever.
