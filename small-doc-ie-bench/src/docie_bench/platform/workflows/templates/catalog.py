"""The built-in template gallery.

Document templates start from a file (``{{input.file}}``: a stored trigger file,
``{filename, content_b64}``, a data: URI, an artifact path or a URL) and parse it
first; text use cases (tickets, meeting notes) start from ``{{input.text}}``.
Step params use the step catalog's names (``input``, ``schema``, ``model``...)
and are built only in the helpers below. Extract steps carry their schema inline
as JSON, so an installed workflow runs even when the schema registry is empty.
"""

from __future__ import annotations

import json
from typing import Any

from docie_bench.platform.workflows.contracts import StepSpec, WorkflowSpec
from docie_bench.platform.workflows.templates.models import (
    RecommendedModel,
    TemplateInput,
    WorkflowTemplate,
)
from docie_bench.schemas.dynamic import DynamicSchemaSpec

EXTRACT_MODEL = "nuextract3"
CHAT_MODEL = "lfm25_350m"

NUEXTRACT = RecommendedModel(
    model="nuextract3",
    label="NuExtract 3",
    role="Structured extraction into the template schema",
)
LFM = RecommendedModel(
    model="lfm25_350m",
    label="LFM2.5 350M",
    role="Checks, summaries and short drafts on CPU",
)
GLINER_PII = RecommendedModel(
    model="gliner-multi-pii",
    label="GLiNER multi PII",
    role="Personal data detection (optional encoder; regex rules run without it)",
)


def _f(name: str, type_: str = "string", description: str | None = None, *fields: Any) -> Any:
    spec: dict[str, Any] = {"name": name, "type": type_}
    if description:
        spec["description"] = description
    if fields:
        spec["fields"] = list(fields)
    return spec


def _schema(document_type: str, *fields: Any) -> DynamicSchemaSpec:
    return DynamicSchemaSpec.model_validate({"document_type": document_type, "fields": fields})


PARSED = "{{steps.parse.output}}"


def _parse(step_id: str = "parse", document: str = "{{input.file}}") -> StepSpec:
    return StepSpec(
        id=step_id, kind="parse", params={"strategy": "auto", "document": document}
    )


def _extract(step_id: str, schema: DynamicSchemaSpec, source: str = PARSED) -> StepSpec:
    inline = json.dumps(schema.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
    return StepSpec(
        id=step_id,
        kind="extract",
        params={"input": source, "schema": inline, "model": EXTRACT_MODEL},
    )


def _chat(step_id: str, system: str, prompt: str) -> StepSpec:
    return StepSpec(
        id=step_id,
        kind="chat",
        params={"model": CHAT_MODEL, "prompt": f"{system}\n\n{prompt}"},
    )


def _text_step(step_id: str, kind: Any, source: str = PARSED, **params: Any) -> StepSpec:
    return StepSpec(id=step_id, kind=kind, params={"input": source, **params})


def _file_input(description: str, example: str, name: str = "file") -> TemplateInput:
    return TemplateInput(name=name, description=description, example=example)


def _text_input(description: str, example: str) -> TemplateInput:
    return TemplateInput(name="text", description=description, example=example)


# --- schemas ---------------------------------------------------------------

SUPPLIER_INVOICE = _schema(
    "supplier_invoice",
    _f("supplier_name", "string", "Legal name of the company issuing the invoice"),
    _f("supplier_vat_number", "string", "Supplier VAT or tax identification number"),
    _f("invoice_number", "string", "Invoice number as printed"),
    _f("invoice_date", "date", "Date the invoice was issued"),
    _f("due_date", "date", "Payment due date, empty when not printed"),
    _f("purchase_order_number", "string", "Customer PO number referenced on the invoice"),
    _f(
        "line_items",
        "list",
        "One entry per invoiced line",
        _f("description", "string"),
        _f("quantity", "number"),
        _f("unit_price", "money"),
        _f("line_total", "money"),
    ),
    _f("subtotal", "money", "Total before tax"),
    _f("tax_total", "money", "Total tax amount"),
    _f("total", "money", "Amount due, tax included"),
    _f("iban", "string", "Supplier bank account for payment"),
)

PURCHASE_ORDER = _schema(
    "purchase_order",
    _f("po_number", "string", "Purchase order number"),
    _f("order_date", "date"),
    _f("buyer_name", "string", "Company placing the order"),
    _f("supplier_name", "string", "Company the order is sent to"),
    _f(
        "line_items",
        "list",
        "One entry per ordered line",
        _f("sku", "string", "Supplier or internal item reference"),
        _f("description", "string"),
        _f("quantity", "number"),
        _f("unit_price", "money"),
    ),
    _f("total", "money", "Order total"),
)

DELIVERY_NOTE = _schema(
    "delivery_note",
    _f("delivery_note_number", "string", "Delivery note or goods receipt number"),
    _f("delivery_date", "date"),
    _f("supplier_name", "string"),
    _f("po_number", "string", "Purchase order the delivery refers to"),
    _f("carrier", "string", "Transport company, when printed"),
    _f(
        "items",
        "list",
        "One entry per delivered line",
        _f("sku", "string"),
        _f("description", "string"),
        _f("quantity_delivered", "number"),
        _f("condition", "string", "Damage or reserve noted for this line, empty if none"),
    ),
    _f("received_by", "string", "Name of the person who signed for the delivery"),
)

IDENTITY_DOCUMENT = _schema(
    "identity_document",
    _f("document_kind", "string", "One of: id_card, passport, residence_permit, driving_licence"),
    _f("document_number", "string"),
    _f("surname", "string"),
    _f("given_names", "string"),
    _f("date_of_birth", "date"),
    _f("place_of_birth", "string"),
    _f("nationality", "string", "Nationality as printed, ISO alpha-3 when shown in the MRZ"),
    _f("issue_date", "date"),
    _f("expiry_date", "date"),
    _f("issuing_authority", "string"),
    _f("address", "string", "Holder address when printed on the document"),
)

CONTRACT_TERMS = _schema(
    "contract_terms",
    _f("title", "string", "Contract title or type, e.g. master services agreement"),
    _f("parties", "list", "Every contracting party", _f("name", "string"), _f("role", "string")),
    _f("effective_date", "date"),
    _f("end_date", "date", "End of the initial term, empty if open-ended"),
    _f("renewal", "string", "Renewal mechanism as written, e.g. tacit renewal for 12 months"),
    _f("termination_notice", "string", "Notice period required to terminate"),
    _f("payment_terms", "string"),
    _f("contract_value", "money", "Total or annual value when stated"),
    _f("liability_cap", "string", "Limitation of liability clause, summarized verbatim"),
    _f("governing_law", "string"),
    _f("jurisdiction", "string", "Competent court or arbitration seat"),
)

CANDIDATE_RESUME = _schema(
    "candidate_resume",
    _f("headline", "string", "Job title shown at the top of the resume"),
    _f("years_experience", "number", "Total years of professional experience"),
    _f(
        "experience",
        "list",
        "One entry per position or assignment",
        _f("employer", "string"),
        _f("title", "string"),
        _f("start_date", "date"),
        _f("end_date", "date", "Empty when the position is current"),
        _f("summary", "string", "One or two sentences on the scope of the role"),
    ),
    _f(
        "education",
        "list",
        None,
        _f("degree", "string"),
        _f("institution", "string"),
        _f("year", "string"),
    ),
    _f("skills", "list", "One entry per skill", _f("skill", "string")),
    _f("languages", "list", None, _f("language", "string"), _f("level", "string")),
)

SUPPORT_TICKET = _schema(
    "support_ticket",
    _f("category", "string", "One of: billing, bug, account, feature_request, how_to, other"),
    _f("priority", "string", "One of: low, normal, high, urgent"),
    _f("product", "string", "Product or module the ticket is about"),
    _f("sentiment", "string", "One of: positive, neutral, negative"),
    _f("customer_reference", "string", "Account, order or contract number quoted by the customer"),
    _f("summary", "string", "The issue in one sentence"),
)

DSAR_REQUEST = _schema(
    "dsar_request",
    _f("requester_name", "string"),
    _f("requester_email", "string"),
    _f(
        "request_type",
        "string",
        "One of: access, rectification, erasure, portability, objection, restriction",
    ),
    _f("received_date", "date"),
    _f(
        "identifiers",
        "list",
        "Customer numbers, emails or phone numbers the requester gives to find their data",
        _f("identifier", "string"),
    ),
    _f("scope", "string", "Which data or processing the request covers, as written"),
)

BANK_STATEMENT = _schema(
    "bank_statement",
    _f("bank_name", "string"),
    _f("account_holder", "string"),
    _f("iban", "string"),
    _f("period_start", "date"),
    _f("period_end", "date"),
    _f("opening_balance", "money"),
    _f("closing_balance", "money"),
    _f(
        "transactions",
        "list",
        "One entry per statement line",
        _f("date", "date"),
        _f("label", "string", "Transaction label as printed"),
        _f("amount", "money", "Negative for debits, positive for credits"),
        _f(
            "category",
            "string",
            "One of: payroll, rent, utilities, suppliers, taxes, bank_fees, transfers, "
            "card_spending, income, other",
        ),
    ),
)

INSURANCE_CLAIM = _schema(
    "insurance_claim",
    _f("policy_number", "string"),
    _f("claimant_name", "string"),
    _f("incident_date", "date"),
    _f("incident_location", "string"),
    _f(
        "claim_type",
        "string",
        "One of: auto, home, health, travel, liability, other",
    ),
    _f("description", "string", "What happened, in the claimant's words, condensed"),
    _f(
        "damaged_items",
        "list",
        None,
        _f("item", "string"),
        _f("estimated_cost", "money"),
    ),
    _f("claimed_amount", "money"),
    _f("third_party_involved", "string", "yes or no, with the third party's name when given"),
    _f("police_report_number", "string"),
)

MEETING_ACTIONS = _schema(
    "meeting_actions",
    _f("meeting_title", "string"),
    _f("meeting_date", "date"),
    _f("attendees", "list", None, _f("name", "string")),
    _f("decisions", "list", "Decisions taken, one per entry", _f("decision", "string")),
    _f(
        "action_items",
        "list",
        "Tasks someone committed to",
        _f("owner", "string"),
        _f("task", "string"),
        _f("due_date", "date"),
    ),
    _f("open_questions", "list", None, _f("question", "string")),
)


# --- templates -------------------------------------------------------------

TEMPLATES: list[WorkflowTemplate] = [
    WorkflowTemplate(
        id="invoice-intake",
        title="Invoice intake",
        industry="finance",
        summary="Supplier invoice to structured lines, totals and a consistency check.",
        description=(
            "Extracts supplier, dates, line items, tax and totals from an invoice, then has a "
            "small model check that the lines add up to the total before the invoice is booked."
        ),
        inputs=[_file_input("Supplier invoice (PDF or scan)", "FA-2026-0412.pdf")],
        workflow=WorkflowSpec(
            name="invoice-intake",
            description="Extract an invoice and check its totals.",
            steps=[
                _parse(),
                _extract("extract", SUPPLIER_INVOICE),
                _chat(
                    "check",
                    "You audit invoices. Answer OK, or list each discrepancy on its own line.",
                    "Do the line totals add up to the subtotal, and subtotal plus tax to the "
                    "total?\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[SUPPLIER_INVOICE],
        sample_output={
            "supplier_name": "Atelier Durand SARL",
            "supplier_vat_number": "FR32123456789",
            "invoice_number": "FA-2026-0412",
            "invoice_date": "2026-11-28",
            "due_date": "2026-12-28",
            "purchase_order_number": "PO-88213",
            "line_items": [
                {
                    "description": "Steel brackets 40mm",
                    "quantity": 200,
                    "unit_price": {"amount": 1.85, "currency": "EUR"},
                    "line_total": {"amount": 370.0, "currency": "EUR"},
                },
                {
                    "description": "Delivery",
                    "quantity": 1,
                    "unit_price": {"amount": 45.0, "currency": "EUR"},
                    "line_total": {"amount": 45.0, "currency": "EUR"},
                },
            ],
            "subtotal": {"amount": 415.0, "currency": "EUR"},
            "tax_total": {"amount": 83.0, "currency": "EUR"},
            "total": {"amount": 498.0, "currency": "EUR"},
            "iban": "FR7630006000011234567890189",
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="po-matching",
        title="Purchase order matching",
        industry="procurement",
        summary="Two-way match of an invoice against its purchase order.",
        description=(
            "Extracts both the invoice and the purchase order, then compares quantities, unit "
            "prices and totals line by line and reports every mismatch before approval."
        ),
        inputs=[
            _file_input("Supplier invoice (PDF or scan)", "FA-2026-0412.pdf", "invoice_file"),
            _file_input("Purchase order (PDF)", "PO-88213.pdf", "po_file"),
        ],
        workflow=WorkflowSpec(
            name="po-matching",
            description="Match an invoice against its purchase order.",
            steps=[
                _parse("parse_invoice", "{{input.invoice_file}}"),
                _parse("parse_order", "{{input.po_file}}"),
                _extract("invoice", SUPPLIER_INVOICE, "{{steps.parse_invoice.output}}"),
                _extract("order", PURCHASE_ORDER, "{{steps.parse_order.output}}"),
                _chat(
                    "match",
                    "You match invoices to purchase orders. Answer MATCH, or list each "
                    "mismatch (line, field, invoice value, order value).",
                    "Invoice:\n{{steps.invoice.output.data}}\n\n"
                    "Purchase order:\n{{steps.order.output.data}}",
                ),
            ],
        ),
        schemas=[SUPPLIER_INVOICE, PURCHASE_ORDER],
        sample_output={
            "po_number": "PO-88213",
            "order_date": "2026-11-12",
            "buyer_name": "Nordline Industries",
            "supplier_name": "Atelier Durand SARL",
            "line_items": [
                {
                    "sku": "BR-40",
                    "description": "Steel brackets 40mm",
                    "quantity": 200,
                    "unit_price": {"amount": 1.85, "currency": "EUR"},
                }
            ],
            "total": {"amount": 370.0, "currency": "EUR"},
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="delivery-receipt",
        title="Delivery note and goods receipt",
        industry="logistics",
        summary="Delivery note to received quantities and damage reserves.",
        description=(
            "Reads a delivery note or goods receipt, extracts what was delivered and any reserve "
            "noted on receipt, and writes a one-paragraph receiving report."
        ),
        inputs=[_file_input("Delivery note or goods receipt (PDF or photo)", "BL-55102.pdf")],
        workflow=WorkflowSpec(
            name="delivery-receipt",
            description="Extract a delivery note and report reserves.",
            steps=[
                _parse(),
                _extract("extract", DELIVERY_NOTE),
                _chat(
                    "report",
                    "You write short receiving reports for a warehouse.",
                    "Summarize this delivery in three sentences; call out any damaged or "
                    "missing line.\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[DELIVERY_NOTE],
        sample_output={
            "delivery_note_number": "BL-55102",
            "delivery_date": "2026-12-02",
            "supplier_name": "Atelier Durand SARL",
            "po_number": "PO-88213",
            "carrier": "Geodis",
            "items": [
                {
                    "sku": "BR-40",
                    "description": "Steel brackets 40mm",
                    "quantity_delivered": 190,
                    "condition": "1 carton crushed",
                }
            ],
            "received_by": "M. Petit",
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="kyc-onboarding",
        title="KYC identity onboarding",
        industry="banking",
        summary="ID document to verified identity fields plus a personal-data inventory.",
        description=(
            "Extracts holder identity, document number and validity dates from an ID card, "
            "passport or residence permit, and lists every personal-data span found for the "
            "compliance file."
        ),
        inputs=[
            _file_input("ID card, passport or residence permit (scan or photo)", "id-card.jpg")
        ],
        workflow=WorkflowSpec(
            name="kyc-onboarding",
            description="Extract an identity document and inventory its personal data.",
            steps=[
                _parse(),
                _extract("extract", IDENTITY_DOCUMENT),
                _text_step("pii", "pii_detect"),
            ],
        ),
        schemas=[IDENTITY_DOCUMENT],
        sample_output={
            "document_kind": "id_card",
            "document_number": "X4RTBPFW4",
            "surname": "MARTIN",
            "given_names": "Claire Anne",
            "date_of_birth": "1988-04-17",
            "place_of_birth": "Lyon",
            "nationality": "FRA",
            "issue_date": "2021-06-03",
            "expiry_date": "2031-06-02",
            "issuing_authority": "Prefecture du Rhone",
        },
        recommended_models=[NUEXTRACT, GLINER_PII],
    ),
    WorkflowTemplate(
        id="contract-review",
        title="Contract review",
        industry="legal",
        summary="Key terms, renewal and liability clauses with a risk note.",
        description=(
            "Pulls parties, term, renewal, notice period, value, liability cap and governing law "
            "out of a contract, then flags clauses a reviewer should look at first."
        ),
        inputs=[_file_input("Contract (PDF)", "msa-nordline-cobalt.pdf")],
        workflow=WorkflowSpec(
            name="contract-review",
            description="Extract key contract terms and flag risks.",
            steps=[
                _parse(),
                _extract("extract", CONTRACT_TERMS),
                _chat(
                    "risks",
                    "You are a contracts paralegal. List at most five points a lawyer should "
                    "review, one per line, most important first.",
                    "Key terms:\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[CONTRACT_TERMS],
        sample_output={
            "title": "Master services agreement",
            "parties": [
                {"name": "Nordline Industries SA", "role": "Client"},
                {"name": "Cobalt IT Services", "role": "Provider"},
            ],
            "effective_date": "2026-01-01",
            "end_date": "2028-12-31",
            "renewal": "Tacit renewal for successive 12-month periods",
            "termination_notice": "3 months before the end of the current term",
            "payment_terms": "45 days end of month",
            "contract_value": {"amount": 240000.0, "currency": "EUR"},
            "liability_cap": "Capped at fees paid in the preceding 12 months",
            "governing_law": "French law",
            "jurisdiction": "Tribunal de commerce de Paris",
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="cv-parsing-anonymized",
        title="Anonymized CV parsing",
        industry="hr",
        summary="Blind-hiring profile: personal data masked before extraction.",
        description=(
            "Masks names, contact details and other personal data first, then extracts "
            "experience, education, skills and languages from the anonymized resume, so "
            "reviewers screen on skills only."
        ),
        inputs=[_file_input("Resume (PDF or scan)", "cv-claire-martin.pdf")],
        workflow=WorkflowSpec(
            name="cv-parsing-anonymized",
            description="Anonymize a resume, then extract a structured profile.",
            steps=[
                _parse(),
                _text_step("anonymize", "anonymize"),
                _extract("extract", CANDIDATE_RESUME, "{{steps.anonymize.output}}"),
            ],
        ),
        schemas=[CANDIDATE_RESUME],
        sample_output={
            "headline": "Senior data engineer",
            "years_experience": 8,
            "experience": [
                {
                    "employer": "<ORG_1>",
                    "title": "Lead data engineer",
                    "start_date": "2022-03-01",
                    "summary": "Built the streaming ingestion platform for 40 product teams.",
                }
            ],
            "education": [
                {"degree": "MSc Computer Science", "institution": "<ORG_2>", "year": "2016"}
            ],
            "skills": [{"skill": "Python"}, {"skill": "Kafka"}, {"skill": "dbt"}],
            "languages": [
                {"language": "French", "level": "Native"},
                {"language": "English", "level": "C1"},
            ],
        },
        recommended_models=[GLINER_PII, NUEXTRACT],
    ),
    WorkflowTemplate(
        id="ticket-triage",
        title="Support ticket triage",
        industry="support",
        summary="Screen, classify and prioritize a ticket, then draft a reply.",
        description=(
            "Screens the incoming message for prompt injection and leaked secrets, classifies "
            "category, priority and sentiment, and drafts a first reply for the agent to edit."
        ),
        inputs=[_text_input("Ticket or email body", "Hello, I was charged twice for ...")],
        workflow=WorkflowSpec(
            name="ticket-triage",
            description="Screen, classify and draft a reply to a support ticket.",
            steps=[
                _text_step(
                    "screen", "guardrails", "{{input.text}}", checks=["prompt_injection", "secrets"]
                ),
                _extract("classify", SUPPORT_TICKET, "{{input.text}}"),
                _chat(
                    "draft",
                    "You are a courteous support agent. Write a reply under 120 words. Never "
                    "promise refunds or dates.",
                    "Ticket:\n{{input.text}}\n\nTriage:\n{{steps.classify.output.data}}",
                ),
            ],
        ),
        schemas=[SUPPORT_TICKET],
        sample_output={
            "category": "billing",
            "priority": "high",
            "product": "Subscriptions",
            "sentiment": "negative",
            "customer_reference": "CUS-20419",
            "summary": "Customer was charged twice for the December subscription.",
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="gdpr-dsar",
        title="GDPR data subject request",
        industry="privacy",
        summary="Qualify a DSAR and find the requester's personal data in records.",
        description=(
            "Extracts who is asking, what right they exercise and the identifiers they give, "
            "then scans the records you provide for personal data so the response can be "
            "assembled within the legal deadline."
        ),
        inputs=[
            _file_input("The request (letter, form or saved email)", "dsar-leroy.pdf"),
            TemplateInput(
                name="records_text",
                description="Records to search (CRM export, tickets, emails)",
                example="customer_id;email;phone ...",
            ),
        ],
        workflow=WorkflowSpec(
            name="gdpr-dsar",
            description="Qualify a data subject request and locate personal data.",
            steps=[
                _parse(),
                _extract("request", DSAR_REQUEST),
                _text_step("search", "pii_detect", "{{input.records_text}}"),
                _chat(
                    "summary",
                    "You assist a data protection officer. Be factual and brief.",
                    "Request:\n{{steps.request.output.data}}\n\nPersonal data found in "
                    "records:\n{{steps.search.output.counts}}\n\nWrite the next steps to "
                    "answer this request.",
                ),
            ],
        ),
        schemas=[DSAR_REQUEST],
        sample_output={
            "requester_name": "Thomas Leroy",
            "requester_email": "thomas.leroy@example.org",
            "request_type": "access",
            "received_date": "2026-12-01",
            "identifiers": [{"identifier": "CUS-77120"}, {"identifier": "+33 6 12 34 56 78"}],
            "scope": "All personal data held about me, including call recordings",
        },
        recommended_models=[NUEXTRACT, GLINER_PII, LFM],
    ),
    WorkflowTemplate(
        id="bank-statement-categorization",
        title="Bank statement categorization",
        industry="finance",
        summary="Statement lines extracted and categorized for bookkeeping.",
        description=(
            "Extracts balances and every transaction from a bank statement, assigns each line a "
            "bookkeeping category, and summarizes spending by category."
        ),
        inputs=[_file_input("Bank statement (PDF)", "releve-2026-11.pdf")],
        workflow=WorkflowSpec(
            name="bank-statement-categorization",
            description="Extract and categorize bank statement transactions.",
            steps=[
                _parse(),
                _extract("extract", BANK_STATEMENT),
                _chat(
                    "summary",
                    "You are a bookkeeper. Answer with one line per category: category, "
                    "total, count.",
                    "Statement:\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[BANK_STATEMENT],
        sample_output={
            "bank_name": "Banque Populaire",
            "account_holder": "Nordline Industries SA",
            "iban": "FR7610107001011234567890129",
            "period_start": "2026-11-01",
            "period_end": "2026-11-30",
            "opening_balance": {"amount": 18250.4, "currency": "EUR"},
            "closing_balance": {"amount": 16102.9, "currency": "EUR"},
            "transactions": [
                {
                    "date": "2026-11-05",
                    "label": "PRLV EDF SA",
                    "amount": {"amount": -312.5, "currency": "EUR"},
                    "category": "utilities",
                },
                {
                    "date": "2026-11-28",
                    "label": "VIR SALAIRES NOV",
                    "amount": {"amount": -1835.0, "currency": "EUR"},
                    "category": "payroll",
                },
            ],
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
    WorkflowTemplate(
        id="insurance-claim",
        title="Insurance claim intake",
        industry="insurance",
        summary="First notice of loss to a structured claim and a routing decision.",
        description=(
            "Extracts policy, incident, damaged items and claimed amount from a claim form or "
            "email, inventories personal data, and recommends fast-track or adjuster review."
        ),
        inputs=[_file_input("Claim form or declaration (PDF or scan)", "sinistre-HAB-118734.pdf")],
        workflow=WorkflowSpec(
            name="insurance-claim",
            description="Extract a claim, inventory personal data and route it.",
            steps=[
                _parse(),
                _extract("extract", INSURANCE_CLAIM),
                _text_step("pii", "pii_detect"),
                _chat(
                    "route",
                    "You triage insurance claims. Answer FAST_TRACK or ADJUSTER on the first "
                    "line, then one sentence explaining why.",
                    "Claim:\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[INSURANCE_CLAIM],
        sample_output={
            "policy_number": "HAB-2024-118734",
            "claimant_name": "Sophie Bernard",
            "incident_date": "2026-11-21",
            "incident_location": "12 rue des Lilas, Nantes",
            "claim_type": "home",
            "description": "Water leak from the upstairs flat damaged the kitchen ceiling.",
            "damaged_items": [
                {"item": "Ceiling", "estimated_cost": {"amount": 1400.0, "currency": "EUR"}},
                {"item": "Microwave oven", "estimated_cost": {"amount": 180.0, "currency": "EUR"}},
            ],
            "claimed_amount": {"amount": 1580.0, "currency": "EUR"},
            "third_party_involved": "yes, upstairs neighbour",
        },
        recommended_models=[NUEXTRACT, GLINER_PII, LFM],
    ),
    WorkflowTemplate(
        id="meeting-notes-actions",
        title="Meeting notes to actions",
        industry="productivity",
        summary="Decisions, owners and due dates out of raw meeting notes.",
        description=(
            "Turns raw notes or a transcript into decisions, action items with owners and due "
            "dates, and open questions, plus a recap ready to send to attendees."
        ),
        inputs=[_text_input("Notes or transcript", "Weekly ops sync - 9 Dec. Present: ...")],
        workflow=WorkflowSpec(
            name="meeting-notes-actions",
            description="Extract decisions and action items, then write a recap.",
            steps=[
                _extract("extract", MEETING_ACTIONS, "{{input.text}}"),
                _chat(
                    "recap",
                    "You write crisp meeting recaps: decisions, then actions as "
                    "'owner - task - due date'.",
                    "Meeting notes, structured:\n{{steps.extract.output.data}}",
                ),
            ],
        ),
        schemas=[MEETING_ACTIONS],
        sample_output={
            "meeting_title": "Weekly ops sync",
            "meeting_date": "2026-12-09",
            "attendees": [{"name": "Claire"}, {"name": "Hugo"}, {"name": "Ines"}],
            "decisions": [{"decision": "Move the warehouse inventory to January 6"}],
            "action_items": [
                {"owner": "Hugo", "task": "Book the extra forklift", "due_date": "2026-12-16"},
                {"owner": "Ines", "task": "Send the staffing plan", "due_date": "2026-12-12"},
            ],
            "open_questions": [{"question": "Do we close the site on December 24?"}],
        },
        recommended_models=[NUEXTRACT, LFM],
    ),
]

_BY_ID = {template.id: template for template in TEMPLATES}


def get_template(template_id: str) -> WorkflowTemplate | None:
    return _BY_ID.get(template_id)
