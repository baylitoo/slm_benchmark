// Copy for the public marketing site. Product names, taglines and icons come
// from lib/products.ts; everything else lives here so the pages stay layout.

import {
  Activity,
  Boxes,
  CalendarClock,
  Code2,
  FileSearch,
  FileText,
  Fingerprint,
  GitBranch,
  Gauge,
  KeyRound,
  Layers,
  ListChecks,
  Lock,
  Network,
  Plug,
  Route,
  ScanText,
  ScrollText,
  ShieldAlert,
  Split,
  Table2,
  Webhook,
  type LucideIcon,
} from "lucide-react";
import type { ProductId } from "@/lib/products";

// TODO(owner): confirm the public contact address before launch.
export const CONTACT_EMAIL = "contact@adbi.fr";
export const CONSOLE_HREF = "/home";
export const SITE_BASE = "/platform";

export function productHref(id: ProductId): string {
  return `${SITE_BASE}/${id}`;
}

export interface Feature {
  icon: LucideIcon;
  title: string;
  body: string;
}

export interface Faq {
  q: string;
  a: string;
}

export interface ProductPageContent {
  eyebrow: string;
  headline: string;
  lede: string;
  problem: { title: string; points: string[] };
  capabilities: Feature[];
  example: { title: string; request: string; response: string };
  integrations: Feature[];
  faq: Faq[];
}

const SHARED_INTEGRATIONS: Feature[] = [
  {
    icon: Plug,
    title: "OpenAI-compatible endpoints",
    body: "/v1/chat/completions, /v1/embeddings and /v1/models: point any OpenAI SDK at your own base URL.",
  },
  {
    icon: Network,
    title: "MCP tools",
    body: "Agents call registered MCP servers as tools, so your models reach your systems without custom glue.",
  },
  {
    icon: KeyRound,
    title: "X-API-Key auth",
    body: "Per-tenant API keys in an X-API-Key header (Bearer accepted on the OpenAI surface).",
  },
];

export const WHY_SELF_HOSTED: Feature[] = [
  {
    icon: Lock,
    title: "Your data stays on your servers",
    body: "Documents, prompts and outputs never cross into a third-party API. No retention policy to audit but your own.",
  },
  {
    icon: Gauge,
    title: "Predictable cost per request",
    body: "Small models on hardware you control: no per-token bill that grows with every document you process.",
  },
  {
    icon: Activity,
    title: "Low, steady latency",
    body: "Inference runs next to your data, on a fleet you size. No shared queue, no rate limit set by someone else.",
  },
  {
    icon: Fingerprint,
    title: "Sovereignty by design",
    body: "Hosting in your jurisdiction keeps personal data processing simple to document under GDPR.",
  },
];

export const USE_CASES: Feature[] = [
  {
    icon: Table2,
    title: "Invoice and order intake",
    body: "Turn PDFs and scans into validated JSON against your schema, with a human review queue for low-confidence fields.",
  },
  {
    icon: ShieldAlert,
    title: "PII redaction before any LLM",
    body: "Detect and mask names, emails and IBANs, send the masked text anywhere, then restore the originals in the answer.",
  },
  {
    icon: FileSearch,
    title: "Document search index",
    body: "Parse, chunk and embed your archive on your own fleet to feed retrieval for internal assistants.",
  },
  {
    icon: CalendarClock,
    title: "Scheduled document pipelines",
    body: "Chain parse, extract and anonymize steps, run them on a cron, and inspect every step of every run.",
  },
];

export const LANDING_SNIPPET = `curl https://ai.example.com/v1/chat/completions \\
  -H "X-API-Key: $ADBI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "lfm2.5-350m",
    "messages": [
      {"role": "user", "content": "Summarise this delivery note in one line."}
    ]
  }'`;

export const PRODUCT_PAGES: Record<ProductId, ProductPageContent> = {
  inference: {
    eyebrow: "Inference",
    headline: "Serve small models on your own fleet, behind one API.",
    lede: "Deploy, route and benchmark open models on the servers you already run. Every application talks to the same OpenAI-compatible endpoint.",
    problem: {
      title: "Frontier APIs are the wrong default for everyday tasks",
      points: [
        "Classification, extraction and short summaries do not need a frontier model, but they pay frontier prices.",
        "Sending customer documents to an external API turns every request into a compliance question.",
        "Self-hosting by hand means scripts, port juggling and no idea which model is actually good at your task.",
      ],
    },
    capabilities: [
      { icon: Boxes, title: "One-click deployments", body: "Load GGUF and encoder models onto serving nodes from the console, with RAM sizing before you deploy." },
      { icon: Network, title: "Serving fleet", body: "A central control plane drives several serving nodes and keeps live status in sync." },
      { icon: Route, title: "Routing", body: "Route by task or cost: send easy requests to the smallest model that handles them." },
      { icon: ListChecks, title: "Benchmarks on your data", body: "Compare models on your own documents and pick on measured accuracy and latency." },
      { icon: Code2, title: "Playground", body: "Chat, extract, embed and rerank interactively before wiring anything into code." },
      { icon: Activity, title: "Observability", body: "Requests, latency and errors per deployment, in one dashboard." },
    ],
    example: {
      title: "Chat completion with the OpenAI SDK",
      request: `from openai import OpenAI

client = OpenAI(base_url="https://ai.example.com/v1", api_key=ADBI_API_KEY)

reply = client.chat.completions.create(
    model="lfm2.5-350m",
    messages=[{"role": "user", "content": "Classify: 'Invoice overdue, please pay.'"}],
)`,
      response: `{
  "id": "chatcmpl-7f3a",
  "object": "chat.completion",
  "model": "lfm2.5-350m",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "billing_reminder"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 21, "completion_tokens": 4, "total_tokens": 25}
}`,
    },
    integrations: SHARED_INTEGRATIONS,
    faq: [
      { q: "Which models can I run?", a: "Open-weight GGUF models through llama.cpp, plus encoder models for embeddings, reranking and classification." },
      { q: "Do I need GPUs?", a: "No. Small models run on CPU servers; GPUs speed things up when you have them." },
      { q: "Can my existing OpenAI code switch over?", a: "Yes. Change the base URL and the API key; the request and response shapes stay the same." },
      { q: "Where does it run?", a: "On your servers or your cloud tenancy. Nothing is sent to ADBI." },
    ],
  },
  documents: {
    eyebrow: "Document Intelligence",
    headline: "From raw documents to structured, searchable data.",
    lede: "Parse PDFs and scans, chunk and embed them for retrieval, and extract validated fields against your own schemas.",
    problem: {
      title: "Documents are where business data goes to hide",
      points: [
        "Invoices, orders and contracts arrive as PDFs and scans that someone retypes.",
        "Generic OCR returns text, not the fields your ERP needs.",
        "Building a retrieval index means stitching together parsers, chunkers and embedding services.",
      ],
    },
    capabilities: [
      { icon: ScanText, title: "Parse", body: "Text, markdown and layout from PDFs and images, with OCR for scans." },
      { icon: Split, title: "Chunk", body: "Retrieval-ready chunks that respect headings, tables and page boundaries." },
      { icon: Layers, title: "Embed", body: "Vectors for chunks, page images or whole PDFs from embedding models on your fleet." },
      { icon: Table2, title: "Extract", body: "Structured JSON against a schema, validated, with evidence for each field." },
      { icon: FileText, title: "Schema studio", body: "Design extraction schemas visually and test them on sample documents." },
      { icon: ListChecks, title: "Human review", body: "Low-confidence results go to a review queue; corrections become training data." },
    ],
    example: {
      title: "Extract an invoice into JSON",
      request: `curl https://ai.example.com/v1/extract/file \\
  -H "X-API-Key: $ADBI_API_KEY" \\
  -F schema_name=invoice \\
  -F model_profile=nuextract3 \\
  -F file=@invoice-0425.pdf`,
      response: `{
  "request_id": "req_91c2",
  "schema_name": "invoice",
  "model_profile": "nuextract3",
  "result": {
    "invoice_number": "F-2026-0425",
    "issue_date": "2026-04-25",
    "supplier": "Atelier Durand SARL",
    "total_amount": 1284.60,
    "currency": "EUR"
  },
  "validation": {"valid": true, "errors": []},
  "latency_ms": 1840
}`,
    },
    integrations: [
      { icon: Plug, title: "REST endpoints", body: "/v1/documents/parse, /chunk and /embed, plus /v1/extract for structured output." },
      ...SHARED_INTEGRATIONS.slice(1),
    ],
    faq: [
      { q: "Which file types are supported?", a: "PDF and common image formats; scanned pages go through OCR first." },
      { q: "Do I have to write a schema?", a: "Start from a built-in schema such as invoice, or design your own in the schema studio." },
      { q: "How do I know an extraction is right?", a: "Every result is validated against the schema, and uncertain ones can be routed to human review." },
      { q: "Can I plug it into my vector database?", a: "Yes. Chunk and embed return plain JSON you can write to any store." },
    ],
  },
  security: {
    eyebrow: "AI Security",
    headline: "Keep personal data out of every prompt.",
    lede: "Detect and anonymize personal data, check prompts for injection and unsafe content, and keep an audit trail of every decision.",
    problem: {
      title: "Every LLM call is a potential data leak",
      points: [
        "Users paste customer records, contracts and emails straight into chat tools.",
        "Prompt injection hidden in a document can redirect an agent.",
        "Without a log, nobody can show what was sent where.",
      ],
    },
    capabilities: [
      { icon: Fingerprint, title: "PII detection", body: "Names, emails, phone numbers, IBANs and more, found by encoder models on your fleet." },
      { icon: Lock, title: "Reversible anonymization", body: "Replace PII with placeholders, call any model, then restore the originals in the answer." },
      { icon: ShieldAlert, title: "Guardrails", body: "Check prompts for injection and unsafe content before they reach a model." },
      { icon: ScrollText, title: "Audit log", body: "Every detection and guardrail decision, searchable and exportable." },
      { icon: Route, title: "Proxy mode", body: "Put the security layer in front of an external LLM without changing your client code." },
      { icon: KeyRound, title: "Tenant isolation", body: "Keys, policies and logs scoped per tenant." },
    ],
    example: {
      title: "Detect personal data",
      request: `curl https://ai.example.com/v1/security/pii/detect \\
  -H "X-API-Key: $ADBI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "gliner-multi-pii",
    "text": "Contact Marie Lefevre at marie.lefevre@example.fr"
  }'`,
      response: `{
  "entities": [
    {"type": "person", "start": 8, "end": 21},
    {"type": "email", "start": 25, "end": 49}
  ]
}`,
    },
    integrations: [
      { icon: Plug, title: "REST endpoints", body: "/v1/security/pii/detect, /anonymize, /deanonymize, /guardrails/check and /audit." },
      ...SHARED_INTEGRATIONS.slice(1),
    ],
    faq: [
      { q: "Does detection run on my servers?", a: "Yes. Detection and anonymization models run on your own serving fleet." },
      { q: "Which languages are covered?", a: "Multilingual models handle French and English out of the box." },
      { q: "Can I get the original values back?", a: "Yes. Anonymization returns a mapping that /deanonymize uses to restore them." },
      { q: "Is this a compliance certification?", a: "No. It is tooling that makes your own GDPR documentation simpler, not a certificate." },
    ],
  },
  workflows: {
    eyebrow: "Workflows",
    headline: "Document and model steps, chained and scheduled.",
    lede: "Compose parse, extract, anonymize and model calls into a pipeline, run it on demand or on a schedule, and see every step of every run.",
    problem: {
      title: "One-off scripts do not survive production",
      points: [
        "A nightly batch is a cron job, three scripts and a shared folder.",
        "When step four fails, nobody knows which documents made it through.",
        "Retries, timeouts and partial reruns get rebuilt for every pipeline.",
      ],
    },
    capabilities: [
      { icon: GitBranch, title: "Step pipelines", body: "Parse, chunk, embed, extract, PII, guardrails, chat, agents and webhooks as steps." },
      { icon: CalendarClock, title: "Schedules", body: "Cron schedules that trigger a workflow with a fixed input." },
      { icon: Activity, title: "Run history", body: "Status, output and errors for every step of every run." },
      { icon: Layers, title: "Durable execution", body: "Steps run on a durable job engine with retries, so a crash does not lose a run." },
      { icon: Webhook, title: "Webhooks", body: "Send results to your systems with an outbound HTTP step." },
      { icon: Code2, title: "API-first", body: "Define, start and inspect workflows from the API as well as the console." },
    ],
    example: {
      title: "Start a run",
      request: `curl https://ai.example.com/v1/workflows/invoice-intake/runs \\
  -H "X-API-Key: $ADBI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"input": {"document_url": "s3://inbox/invoice-0425.pdf"}}'`,
      response: `{
  "id": "run_5d18",
  "workflow": "invoice-intake",
  "status": "succeeded",
  "trigger": "api",
  "steps": [
    {"id": "parse", "status": "succeeded"},
    {"id": "extract", "status": "succeeded"},
    {"id": "notify_erp", "status": "succeeded"}
  ]
}`,
    },
    integrations: [
      { icon: Plug, title: "REST endpoints", body: "/v1/workflows for definitions, /runs for executions, /schedules for cron triggers." },
      ...SHARED_INTEGRATIONS.slice(1),
    ],
    faq: [
      { q: "Which steps are available?", a: "Parse, chunk, embed, extract, PII detection, anonymization, guardrails, chat, agents and outbound HTTP." },
      { q: "Can a step use the output of a previous one?", a: "Yes. Reference it as {{steps.<id>.output}} in any string parameter." },
      { q: "What happens if a step fails?", a: "The run records the error on that step; durable execution retries transient failures." },
      { q: "Do I need a separate scheduler?", a: "No. Schedules are part of the product and trigger runs directly." },
    ],
  },
};
