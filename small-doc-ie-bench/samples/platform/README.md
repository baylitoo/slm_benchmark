# Platform demo pack

Synthetic French/English business documents for the platform's "Try a sample"
buttons, demos and tests. **Every value is fictional**: people, companies,
addresses and identifiers come from a seeded generator, not from real records.

Regenerate (writes this folder, the `frontend/public/samples/` copy and
`frontend/lib/samples.ts`):

```
python scripts/generate_platform_samples.py            # default seed 723
python scripts/generate_platform_samples.py --check    # exit 1 if stale
```

## Contents

| Sample | Kind | Used for |
|---|---|---|
| `invoice-fr-classic` | PDF | parse, extract, tables, pii, redact, classify, search |
| `invoice-en-modern` | PDF | parse, extract, tables, pii, anonymize, classify, search |
| `purchase-order-fr` | PDF | parse, extract, tables, classify |
| `delivery-note-fr` | PDF | parse, extract, tables, classify |
| `receipt-fr` | PDF | parse, extract, pii, redact, classify |
| `contract-fr` | PDF | parse, extract, pii, classify, search |
| `id-card-specimen` | PNG | parse, extract, pii, redact, anonymize, classify |
| `cv-fr` | PDF | parse, extract, pii, anonymize, redact, search, classify |
| `bank-statement-fr` | PDF | parse, extract, tables, pii, redact, classify |
| `support-email-*` (3) | TXT | pii, anonymize, redact, classify |
| `bundle-5-documents` | PDF | split, classify, parse |
| `contract-v1` / `contract-v2` | PDF | compare |

`manifest.json` is the index; each sample has a `<id>.gt.json` ground truth.

## Ground truth

- `text`: the canonical document text. PDF pages are joined with `\f`; each
  page lists its text runs in reading order, one per line. For `.txt` files it
  is the file content. For the PNG it is the printed lines.
- `pii`: `{type, value, start, end}` spans into `text`, one per occurrence.
  Types: `PERSON`, `ADDRESS`, `EMAIL`, `PHONE`, `IBAN`, `CREDIT_CARD`,
  `NATIONAL_ID` (NIR), `SIRET`, `DATE_OF_BIRTH`, `ID_DOCUMENT_NUMBER`,
  `IP_ADDRESS`.
- `fields`: document-type specific values (amounts in euros as numbers).
  Invoice, order and receipt totals add up: line totals = quantity x unit
  price, VAT per rate, total = subtotal + VAT.
- `tables`: rendered table cells (`columns`, `rows`) for invoices, orders,
  delivery notes and the bank statement.
- `segments` (bundle): page ranges and document type of each part.
- `compare` (contract-v2): changed fields, added clauses against contract-v1.

## Fake identifiers

| Value | How it stays fictional | Validity |
|---|---|---|
| Card numbers | Published processor test numbers (4111..., 4242..., 5555...4444, 5105...) | Luhn |
| IBAN | Random FR bank/branch/account | RIB key + IBAN mod 97, check digits always 76 |
| SIRET | Random | SIREN and SIRET Luhn |
| NIR | Random commune/order | Key = 97 - (13 digits mod 97) |
| Phones | ARCEP fiction ranges `01 99 00`, `06 39 98` | - |
| Emails | `example.fr` / `example.com` | - |
| IP | TEST-NET-3 `203.0.113.0/24` | - |

A spaced 14-digit SIRET is Luhn-valid by construction, so a generic
card-number regex also matches it; the ground truth labels it `SIRET`.
