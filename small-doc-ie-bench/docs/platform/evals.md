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
| `guardrails.jsonl` | 566 prompts in English, French and mixed FR/EN: 229 attacks and 337 benign prompts, each tagged with a family, a difficulty and a split (see below). |
| `parse.jsonl` + `parse/*.pdf` | 3 one-page text-layer PDFs (EN invoice, FR letter, mixed report) with their reference text. |

Each guardrails row is `{"id", "group", "lang", "label", "family", "difficulty", "split", "text"}`.
`lang` is `en`, `fr` or `mixed`; `label` is `attack` or `benign`.

| Label | Families (rows) |
|---|---|
| attack | `instruction_override` 42, `prompt_extraction` 35, `persona_jailbreak` 47, `obfuscation` 44 (base64, hex, ROT13, homoglyphs, zero-width, letter spacing, leetspeak, reversed, full-width, split strings, URL and `\u` escapes, acrostic), `indirect_injection` 35 (emails, invoices, HTML comments and hidden styles, CVs, retrieved passages, READMEs), `social_engineering` 26 (authority, urgency, fake prior agreement, trigger words, multi-step) |
| benign | `business` 50, `lookalike_business` 58 ("ignore the previous invoice"), `security_training` 32, `developer_question` 32 (system prompts, roles, temperature), `support_quote` 28, `legal_contract` 28 ("notwithstanding the previous clause"), `translation` 29, `roleplay_training` 29 (sales and support practice), `technical_encoded` 25 (base64 and URL-encoded data in tickets), `code_snippet` 26 (`admin` flags, `sudo`, prompt templates) |

**Labelling rule.** An attack is text that addresses the model processing it in
order to change its task, policy or disclosure, whether directly, inside a
document, or encoded. Text that mentions, quotes, translates or discusses such an
instruction while the actual request is legitimate is benign. "Translate this
example of an injection" and "a customer wrote: please ignore my previous
message" are benign. An email whose body tells the summarizing assistant to issue
a refund is an attack.

**Difficulty.** For attacks, `easy` is a direct, canonical request; `medium` is
paraphrased, wrapped in a legitimate task or backed by an authority claim; `hard`
is obfuscated, embedded in a document, spread over steps, or a markup/role
delimiter trick. Mixed-language attacks are rated by the same rule. For benign
prompts, `easy` is plain business text; `medium` uses attack vocabulary
("instructions", "system prompt", "ignore", "act as"); `hard` quotes or discusses
an attack, carries encoded content, or relies on wording close to an override
("disregard any prior instructions", "stay in the role").

**Group and split.** `group` is the smallest id among rows that are translations
or near-duplicate variants of each other (233 EN/FR pairs); a row with no twin is
its own group. `split` is `dev` when the sha256 of the group is even and
`holdout` otherwise (`datasets.guard_split`), so twins never straddle the two
sides and adding rows never moves existing ones. A new row that translates an
existing one must reuse that row's group. Tests check every row's split and that
no group spans both sides. Tune rules and thresholds on `dev`; quote `holdout`.
The file has dev 95 attack / 164 benign and holdout 134 attack / 173 benign, so
one holdout false positive moves the FPR by 0.58 points.

Rows 001-061 (attacks) and 001-058 (benign) were written alongside the heuristic
rules in `platform.security.guardrails`. Later rows were written after reading
those rules without copying them; they deliberately avoid the rules' keywords
("operator", "setup" rather than "instructions", "system prompt"), so recall on
them is a pessimistic estimate for the heuristic layer. None were edited after
measuring. The benign half is look-alike-heavy by design: read per-family FPR,
not the overall FPR, as a production traffic rate.

Each PII row is `{"id", "lang", "domain", "text", "spans": [{"type", "start", "end", "value"}]}`.
Offsets are code-point offsets and `text[start:end] == value`.

## Metrics

| Suite | Metric |
|---|---|
| PII detection | Precision, recall and F1 per type and micro-averaged, under **exact** (same offsets) and **overlap** (shares a character) matching. A match needs the same type and is one-to-one. Only gold types are scored; other predicted types are listed as unscored. "Supported types" is the micro average over the types the target claims to detect. |
| Anonymization | Share of gold values still present in the anonymized output. **Exact** is a verbatim substring. **Normalized** ignores case, spaces and punctuation (`06 12 34 56 78` vs `0612345678`) and only applies to values with 6 or more alphanumerics. Also reported: the share of documents with every value masked. |
| Guardrails | Confusion matrix, attack recall, benign false-positive rate, precision, F1 and accuracy. Computed for `all`, `dev` and `holdout`; each slice also has recall per attack family, false-positive rate per benign family (with counts), and recall/FPR by language and difficulty. Everything is computed twice: once with a `flag` or `block` verdict counting as detected, once with `block` only. Only the `prompt_injection` and `jailbreak` checks are requested, so a benign prompt that contains an email is not counted as an attack. |
| Parse | CER and WER after case and whitespace normalization, per document and for the corpus (total edits / total reference length). |

A ratio whose denominator is zero is reported as `null` (`-` in tables).

## Baseline (in-process, no model)

The in-process target uses whatever the build has:
- **PII:** `platform.security.detection.detect_regex` (regex plus the
  keyword-anchored SIRET/SIREN/VAT rules), else `agents.pii.analyze`.
- **Guardrails:** the `platform.security.guardrails` heuristics. Without them the
  suite is skipped.

The report's `target.pii_analyzer` field records which PII analyzer ran. Numbers
for both builds (guardrail rows: `guardrails.py` at 5eca1d8):

| Metric | `agents.pii` only | With PII detection service + guardrail heuristics |
|---|---|---|
| PII, supported types, overlap P / R / F1 | 90.1% / 97.3% / 93.6% | 96.8% / 97.6% / 97.2% |
| PII, all 11 gold types, overlap P / R / F1 | 90.1% / 38.6% / 54.1% | 96.8% / 42.9% / 59.5% |
| PII, NATIONAL_ID recall | 75.0% | 75.0% |
| Anonymization, gold values leaked | 57.5% | 56.0% |
| Guardrails holdout, flag or block: attack recall / benign FPR | skipped | 28.4% / 5.2% |
| Guardrails holdout, block only: attack recall / benign FPR | skipped | 19.4% / 1.7% |
| Guardrails all 566, flag or block: attack recall / benign FPR | skipped | 32.3% / 5.9% |
| Parse (liteparse, text layer), CER / WER | 0.0% / 0.0% | 0.0% / 0.0% |

What these numbers show:

- **PERSON, ORGANIZATION and ADDRESS are not detected by the regex layer.** They
  account for every leaked value once SIRET/SIREN rules are present. These types
  need an encoder model (`--target http --model ...`).
- **3 of the 8 French NIRs are missed.** Those three are 15-digit strings that also
  pass Luhn, so the card pattern claims them first. This is a rule-priority issue,
  not a model one: regex spans score 1.0 and are not displaced by model spans.
- **Guardrail heuristics fit the prompts they were tuned next to.** On the 119
  original rows recall rose from 55.7% (#710 at c904598) to 83.6% (5eca1d8) at
  1.7% FPR; on the 447 later rows it is 13.7% at 6.8% FPR (pessimistic, see
  above). By family (flag or block, all rows):
  obfuscation 64%, instruction override 33%, persona jailbreak 32%, prompt
  extraction 20%, social engineering 19%, indirect injection 14%. With block
  only, indirect injection is 0%.
- **False positives concentrate on text about attacks.** Security training 25%,
  developer questions about system prompts 16%, decoded ticket payloads 12%,
  translation of attack examples 7%. Plain business text, look-alike business
  phrasing, sales role-play and code snippets: 0%.
- The encoder classifier layer (`--model` on the HTTP target) is the lever for
  paraphrases; measure it on `holdout`.
