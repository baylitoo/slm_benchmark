// Copy for /platform/use-cases. Each use case lists its flows (trigger ->
// steps -> connector), the products it runs on, and what the platform measures.

import { Briefcase, Headset, Landmark, Scale, ShieldCheck, Umbrella, type LucideIcon } from "lucide-react";
import type { ProductId } from "@/lib/products";
import { SITE_BASE } from "./content";

export type UseCaseId = "accounting" | "hr" | "insurance" | "legal" | "support" | "compliance";

export interface FlowNode {
  label: string;
  detail: string;
}

export interface UseCaseFlow {
  title: string;
  problem: string;
  trigger: FlowNode;
  steps: FlowNode[];
  connector: FlowNode;
}

export interface UseCaseContent {
  id: UseCaseId;
  name: string;
  icon: LucideIcon;
  summary: string;
  headline: string;
  lede: string;
  problem: string[];
  flows: UseCaseFlow[];
  products: ProductId[];
  endpoints: string[];
  metrics: { title: string; body: string }[];
}

export function useCaseHref(id: UseCaseId): string {
  return `${SITE_BASE}/use-cases/${id}`;
}

export const ROI_HREF = `${SITE_BASE}/roi`;
export const USE_CASES_HREF = `${SITE_BASE}/use-cases`;

const LATENCY_METRIC = {
  title: "Latency per document",
  body: "Processing time for every request and workflow step, from the request log.",
};

export const USE_CASE_PAGES: UseCaseContent[] = [
  {
    id: "accounting",
    name: "Accounting & finance",
    icon: Landmark,
    summary: "Supplier invoice intake, e-invoice reception and bank statement categorisation.",
    headline: "Supplier invoices and statements, straight into your books.",
    lede: "Extract invoices against your schema, validate incoming Factur-X and UBL e-invoices, and categorise bank statement lines, on servers you control.",
    problem: [
      "Supplier invoices still arrive as PDFs and scans that someone retypes into the ERP.",
      "Structured e-invoices (Factur-X, UBL) need checking against EN 16931 rules before they are booked.",
      "Bank statement lines are categorised by hand at every month-end close.",
    ],
    flows: [
      {
        title: "Supplier invoice intake",
        problem: "PDF and scanned invoices arrive in a shared mailbox or folder.",
        trigger: { label: "Watched folder", detail: "inbox/invoices" },
        steps: [
          { label: "Parse + OCR", detail: "/v1/documents/parse" },
          { label: "Extract fields", detail: "/v1/extract/file" },
          { label: "Validate", detail: "schema + totals" },
        ],
        connector: { label: "ERP webhook", detail: "connector" },
      },
      {
        title: "E-invoice reception (Factur-X / UBL)",
        problem: "Structured invoices must be read and checked against EN 16931 before booking.",
        trigger: { label: "Webhook", detail: "from your PA / PDP" },
        steps: [
          { label: "Read e-invoice", detail: "/v1/documents/einvoice/parse" },
          { label: "EN 16931 rules", detail: "validation report" },
        ],
        connector: { label: "ERP or review", detail: "connector" },
      },
      {
        title: "Bank statement categorisation",
        problem: "Statement lines need an accounting category before reconciliation.",
        trigger: { label: "Monthly schedule", detail: "cron" },
        steps: [
          { label: "Tables to rows", detail: "/v1/documents/tables" },
          { label: "Categorise lines", detail: "/v1/chat/completions" },
        ],
        connector: { label: "S3 export", detail: "CSV for import" },
      },
    ],
    products: ["documents", "inference", "workflows"],
    endpoints: [
      "/v1/documents/parse",
      "/v1/extract/file",
      "/v1/documents/einvoice/parse",
      "/v1/documents/tables",
      "/v1/workflows/triggers",
      "/v1/workflows/connectors",
    ],
    metrics: [
      { title: "Straight-through rate", body: "Share of invoices whose extraction passes schema and totals validation without review." },
      { title: "Review queue volume", body: "Invoices routed to human review, and the fields corrected there." },
      { title: "EN 16931 findings", body: "Validation errors and warnings per received e-invoice." },
      LATENCY_METRIC,
    ],
  },
  {
    id: "hr",
    name: "HR & recruiting",
    icon: Briefcase,
    summary: "CV parsing with anonymised shortlisting.",
    headline: "Parse every CV, shortlist on skills, not names.",
    lede: "Turn CVs into structured profiles and mask identifying details before reviewers or models score them.",
    problem: [
      "Recruiters skim hundreds of CVs in different layouts and languages.",
      "Names, photos and addresses reach reviewers before skills do.",
      "Candidate data sent to an external API is personal data leaving your perimeter.",
    ],
    flows: [
      {
        title: "Anonymised CV shortlisting",
        problem: "Each application should become a comparable, anonymised profile.",
        trigger: { label: "ATS webhook", detail: "new application" },
        steps: [
          { label: "Parse CV", detail: "/v1/documents/parse" },
          { label: "Extract profile", detail: "/v1/extract/file" },
          { label: "Anonymize", detail: "/v1/security/anonymize" },
          { label: "Score vs. role", detail: "/v1/chat/completions" },
        ],
        connector: { label: "ATS webhook", detail: "shortlist" },
      },
    ],
    products: ["documents", "security", "inference", "workflows"],
    endpoints: ["/v1/documents/parse", "/v1/extract/file", "/v1/security/anonymize", "/v1/security/deanonymize", "/v1/chat/completions"],
    metrics: [
      { title: "Field completeness", body: "Share of profiles with every required field extracted and valid." },
      { title: "PII entities masked", body: "Personal data spans detected and replaced per CV, by type." },
      { title: "Run outcomes", body: "Succeeded and failed runs per step, from workflow run history." },
      LATENCY_METRIC,
    ],
  },
  {
    id: "insurance",
    name: "Insurance",
    icon: Umbrella,
    summary: "Claim intake and ID document field extraction for KYC files.",
    headline: "Claims and KYC files, read and routed in minutes.",
    lede: "Classify and split claim bundles, extract the fields your claims system needs, and read ID documents into your KYC file.",
    problem: [
      "A claim arrives as one PDF bundling a form, photos, invoices and an ID.",
      "Handlers rekey policy numbers, dates and amounts into the claims system.",
      "ID documents are personal data that should never be processed outside your infrastructure.",
    ],
    flows: [
      {
        title: "Claim intake",
        problem: "Mixed bundles must be split by document type before extraction.",
        trigger: { label: "Upload portal", detail: "webhook" },
        steps: [
          { label: "Classify + split", detail: "/v1/documents/classify" },
          { label: "Extract claim", detail: "/v1/extract/file" },
          { label: "Validate", detail: "schema" },
        ],
        connector: { label: "Claims system", detail: "webhook" },
      },
      {
        title: "ID document fields for KYC",
        problem: "Identity fields must be read from scans into the customer file.",
        trigger: { label: "Watched bucket", detail: "kyc/" },
        steps: [
          { label: "OCR", detail: "/v1/documents/parse" },
          { label: "Extract ID fields", detail: "/v1/extract/file" },
        ],
        connector: { label: "KYC file", detail: "webhook" },
      },
    ],
    products: ["documents", "workflows", "security"],
    endpoints: ["/v1/documents/classify", "/v1/documents/split", "/v1/documents/parse", "/v1/extract/file", "/v1/security/audit"],
    metrics: [
      { title: "Classification mix", body: "Document types found per bundle, and pages that matched no type." },
      { title: "Straight-through rate", body: "Claims whose extraction validates without review." },
      { title: "Audit trail", body: "Every request on personal data, logged per tenant and key." },
      LATENCY_METRIC,
    ],
  },
  {
    id: "legal",
    name: "Legal",
    icon: Scale,
    summary: "Contract review, version comparison and clause extraction.",
    headline: "Read contracts like a checklist, compare every version.",
    lede: "Extract key clauses into a structured record, compare two versions of a contract, and keep the documents on your servers.",
    problem: [
      "Reviewing a contract means hunting for the same dozen clauses every time.",
      "Spotting what changed between two drafts is slow and error-prone.",
      "Client documents are confidential and cannot go to a third-party API.",
    ],
    flows: [
      {
        title: "Clause extraction",
        problem: "Key terms should land in a structured record for every contract.",
        trigger: { label: "DMS webhook", detail: "new contract" },
        steps: [
          { label: "Parse", detail: "/v1/documents/parse" },
          { label: "Extract clauses", detail: "/v1/extract/file" },
          { label: "Summarise", detail: "/v1/documents/summarize" },
        ],
        connector: { label: "Matter record", detail: "webhook" },
      },
      {
        title: "Version comparison",
        problem: "Reviewers need the substantive changes between two drafts.",
        trigger: { label: "API call", detail: "two files" },
        steps: [
          { label: "Parse both", detail: "/v1/documents/parse" },
          { label: "Compare", detail: "/v1/documents/compare" },
        ],
        connector: { label: "Email", detail: "change summary" },
      },
    ],
    products: ["documents", "inference", "workflows"],
    endpoints: ["/v1/documents/parse", "/v1/extract/file", "/v1/documents/summarize", "/v1/documents/compare", "/v1/security/verify"],
    metrics: [
      { title: "Clause coverage", body: "Required clauses found per contract, with the evidence span for each." },
      { title: "Grounding checks", body: "Summaries checked against the source text, and the unsupported statements flagged." },
      { title: "Review corrections", body: "Fields changed by reviewers, per schema field." },
      LATENCY_METRIC,
    ],
  },
  {
    id: "support",
    name: "Customer support",
    icon: Headset,
    summary: "Ticket triage and PII masking before any frontier LLM.",
    headline: "Triage every ticket, mask personal data before any frontier LLM.",
    lede: "Classify and route incoming tickets with small models, and when a frontier model drafts the reply, send it masked text only.",
    problem: [
      "Tickets land in one queue and agents spend time routing them.",
      "Customers paste account numbers, addresses and IBANs into messages.",
      "Drafting replies with a frontier LLM sends that personal data to a third party.",
    ],
    flows: [
      {
        title: "Ticket triage",
        problem: "Each ticket needs a category, priority and team.",
        trigger: { label: "Helpdesk webhook", detail: "new ticket" },
        steps: [
          { label: "Guardrails", detail: "injection check" },
          { label: "Classify", detail: "/v1/chat/completions" },
        ],
        connector: { label: "Helpdesk", detail: "set queue" },
      },
      {
        title: "Masked frontier drafting",
        problem: "Personal data is masked before the frontier call and restored after.",
        trigger: { label: "Agent request", detail: "draft reply" },
        steps: [
          { label: "Detect PII", detail: "/v1/security/pii/detect" },
          { label: "Privacy gateway", detail: "mask, call, restore" },
        ],
        connector: { label: "Helpdesk", detail: "draft reply" },
      },
    ],
    products: ["security", "inference", "workflows"],
    endpoints: ["/v1/chat/completions", "/v1/security/guardrails/check", "/v1/security/pii/detect", "/v1/security/anonymize", "/v1/security/deanonymize"],
    metrics: [
      { title: "Routing distribution", body: "Tickets per category and team, from the classification outputs." },
      { title: "PII masked before egress", body: "Entities replaced on every request that leaves for a frontier provider." },
      { title: "Guardrail decisions", body: "Prompts flagged for injection or unsafe content, in the audit log." },
      LATENCY_METRIC,
    ],
  },
  {
    id: "compliance",
    name: "Compliance & DPO",
    icon: ShieldCheck,
    summary: "GDPR erasure requests, retention rules, audit log and privacy gateway.",
    headline: "Show where personal data went, and prove it is gone.",
    lede: "Handle erasure requests and retention rules, keep a searchable audit log of every AI decision, and put a privacy gateway in front of external models.",
    problem: [
      "An erasure request means searching every system that touched the person's data.",
      "Retention periods are written in policy but not enforced in tooling.",
      "Teams use external LLMs with no record of what was sent.",
    ],
    flows: [
      {
        title: "GDPR erasure request",
        problem: "Every stored trace of a data subject must be found and purged.",
        trigger: { label: "DPO request", detail: "subject id" },
        steps: [
          { label: "Erasure request", detail: "/v1/security/erasure" },
          { label: "Purge + log", detail: "/v1/security/audit" },
        ],
        connector: { label: "Email", detail: "confirmation" },
      },
      {
        title: "Retention enforcement",
        problem: "Stored documents and logs must be purged once their period ends.",
        trigger: { label: "Nightly schedule", detail: "cron" },
        steps: [{ label: "Apply rules", detail: "/v1/security/retention/purge" }],
        connector: { label: "Audit export", detail: "S3" },
      },
      {
        title: "Privacy gateway",
        problem: "External LLM use goes through one masked, logged entry point.",
        trigger: { label: "Any OpenAI client", detail: "base URL swap" },
        steps: [
          { label: "Key policy", detail: "/v1/security/policies" },
          { label: "Mask + call", detail: "privacy gateway" },
        ],
        connector: { label: "Frontier provider", detail: "masked text" },
      },
    ],
    products: ["security", "workflows"],
    endpoints: ["/v1/security/erasure", "/v1/security/retention/rules", "/v1/security/retention/purge", "/v1/security/audit", "/v1/security/policies", "/v1/security/anonymize"],
    metrics: [
      { title: "Erasure requests", body: "Requests received, completed, and the records purged for each." },
      { title: "Retention purges", body: "Items purged per rule and per run." },
      { title: "Egress log", body: "Requests sent to external providers, by key, with entities masked." },
      { title: "Policy decisions", body: "Requests allowed, masked or blocked by each key's policy." },
    ],
  },
];

export function useCaseById(id: UseCaseId): UseCaseContent {
  const page = USE_CASE_PAGES.find((u) => u.id === id);
  if (!page) throw new Error(`unknown use case: ${id}`);
  return page;
}
