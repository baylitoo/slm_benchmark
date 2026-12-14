// Navigation data for the LiteLLM-style sidebar.
//
// IMPORTANT: two separate structures on purpose.
//   • NAV_GROUPS  — PRESENTATION only (grouped, with duplicate SectionIds for
//                   split sub-views like Models/Deployments). The sidebar reads
//                   this.
//   • SECTIONS    — the flat, de-duped list of the unique sections. The
//                   AppShell mount loop reads THIS so each section (and its
//                   pollers) mounts exactly once.
//
// Clicking a nav item still calls the existing `setActive(id)` — no router, no
// context. An optional `view` is a lightweight deep-link hint the target page
// reads to pick its default sub-view; it never changes data flow.

import {
  FlaskConical,
  Boxes,
  Server,
  Gauge,
  Play,
  History,
  BarChart3,
  Bot,
  LayoutGrid,
  PlusCircle,
  ClipboardCheck,
  Download,
  FileStack,
  Wrench,
  KeyRound,
  Network,
  GitBranch,
  Scale,
  Bot as BotIcon,
  Home,
  Compass,
  FileSearch,
  Scissors,
  Binary,
  ScanEye,
  EyeOff,
  ShieldAlert,
  ScrollText,
  Workflow,
  CalendarClock,
  ListChecks,
  Search,
  Tags,
  Table2,
  Languages,
  FileX2,
  Route,
  ShieldCheck,
  BadgeCheck,
  Webhook,
  LayoutTemplate,
  Plug,
  PiggyBank,
  BookOpen,
  Rocket,
  Layers3,
  Timer,
  Receipt,
  type LucideIcon,
} from "lucide-react";
import type { ProductId } from "@/lib/products";

export type SectionId =
  | "playground"
  | "deploy"
  | "agents"
  | "benchmark"
  | "schemas"
  | "review"
  | "observability"
  | "fleet"
  | "routing"
  | "evaluators"
  | "api-keys"
  | "home"
  | "documents"
  | "security"
  | "workflows"
  | "savings"
  | "api-reference"
  | "getting-started";

export interface NavItem {
  id: SectionId;
  label: string;
  icon: LucideIcon;
  /** Optional sub-view hint for pages that split one section into tabs. */
  view?: string;
}

export interface NavGroup {
  heading: string;
  /** Product whose sidebar shows this group; "platform" shows under every product. */
  product: ProductId | "platform";
  items: NavItem[];
}

/** Presentation: the grouped sidebar. May repeat a SectionId across sub-items. */
export const NAV_GROUPS: NavGroup[] = [
  {
    heading: "Platform",
    product: "platform",
    items: [
      { id: "home", label: "Home", icon: Home },
      { id: "getting-started", label: "Getting started", icon: Rocket },
    ],
  },
  {
    heading: "Document Intelligence",
    product: "documents",
    items: [
      { id: "documents", label: "Overview", icon: Compass, view: "overview" },
      { id: "documents", label: "Parse", icon: FileSearch, view: "parse" },
      { id: "documents", label: "Chunk", icon: Scissors, view: "chunk" },
      { id: "documents", label: "Embed", icon: Binary, view: "embed" },
      { id: "documents", label: "Search & Ask", icon: Search, view: "search" },
      { id: "documents", label: "Classify & Split", icon: Tags, view: "classify" },
      { id: "documents", label: "Tables", icon: Table2, view: "tables" },
      { id: "documents", label: "Transform", icon: Languages, view: "transform" },
      { id: "documents", label: "E-invoicing", icon: Receipt, view: "einvoice" },
      { id: "documents", label: "Batch jobs", icon: Layers3, view: "batch" },
    ],
  },
  {
    heading: "AI Security",
    product: "security",
    items: [
      { id: "security", label: "Overview", icon: Compass, view: "overview" },
      { id: "security", label: "PII detection", icon: ScanEye, view: "pii" },
      { id: "security", label: "Anonymize", icon: EyeOff, view: "anonymize" },
      { id: "security", label: "Guardrails", icon: ShieldAlert, view: "guardrails" },
      { id: "security", label: "PDF redaction", icon: FileX2, view: "redact" },
      { id: "security", label: "Privacy gateway", icon: Route, view: "gateway" },
      { id: "security", label: "Answer verification", icon: BadgeCheck, view: "verify" },
      { id: "security", label: "Policies", icon: ShieldCheck, view: "policies" },
      { id: "security", label: "Data retention", icon: Timer, view: "retention" },
      { id: "security", label: "Audit log", icon: ScrollText, view: "audit" },
    ],
  },
  {
    heading: "Workflows",
    product: "workflows",
    items: [
      { id: "workflows", label: "Overview", icon: Compass, view: "overview" },
      { id: "workflows", label: "Templates", icon: LayoutTemplate, view: "templates" },
      { id: "workflows", label: "Builder", icon: Workflow, view: "builder" },
      { id: "workflows", label: "Triggers", icon: Webhook, view: "triggers" },
      { id: "workflows", label: "Connectors", icon: Plug, view: "connectors" },
      { id: "workflows", label: "Schedules", icon: CalendarClock, view: "schedules" },
      { id: "workflows", label: "Runs", icon: ListChecks, view: "runs" },
    ],
  },
  {
    heading: "Serving",
    product: "inference",
    items: [
      { id: "playground", label: "Playground", icon: FlaskConical },
      { id: "deploy", label: "Catalog", icon: LayoutGrid, view: "catalog" },
      { id: "deploy", label: "Models", icon: Boxes, view: "models" },
      { id: "deploy", label: "Deployments", icon: Server, view: "deployments" },
      { id: "deploy", label: "Downloads", icon: Download, view: "downloads" },
      { id: "deploy", label: "MCP Tools", icon: Wrench, view: "mcp" },
      { id: "deploy", label: "Sizing", icon: Gauge, view: "sizing" },
      // Separate section, not a Deploy sub-view: it is about the NODES
      // rather than what is deployed on them, and it has its own endpoint.
      { id: "fleet", label: "Fleet", icon: Network },
    ],
  },
  {
    heading: "Agents",
    product: "inference",
    items: [
      // "Templates", not "Catalog" — Serving's Catalog (HF Hub browse-to-seed)
      // already owns that word; this is the preconfigured agent starting points
      // (Security Proxy, OCR Agent, …), a different concept entirely.
      { id: "agents", label: "Templates", icon: LayoutGrid, view: "catalog" },
      { id: "agents", label: "My Agents", icon: Bot, view: "instances" },
      { id: "agents", label: "Create", icon: PlusCircle, view: "create" },
      { id: "evaluators", label: "Evaluators", icon: Scale },
      { id: "review", label: "Agent runs", icon: BotIcon, view: "agent-runs" },
    ],
  },
  {
    heading: "Benchmark",
    product: "inference",
    items: [
      // Above Run on purpose: a policy is a thing you build once and then
      // select, so it belongs beside the runs that consume it rather than
      // buried in the run form that needed one.
      { id: "routing", label: "Routing", icon: GitBranch },
      { id: "benchmark", label: "Run", icon: Play, view: "run" },
      { id: "benchmark", label: "Results", icon: History, view: "results" },
      { id: "benchmark", label: "Batch", icon: FileStack, view: "batch" },
    ],
  },
  {
    heading: "Extract",
    product: "documents",
    // Two queues over one table: documents (fields to correct) and agent runs
    // flagged by an evaluator (approve or reject only).
    items: [
      { id: "schemas", label: "Schemas", icon: FileStack },
      { id: "review", label: "Review", icon: ClipboardCheck, view: "documents" },
    ],
  },
  {
    heading: "Settings",
    product: "platform",
    // A management surface, not a dashboard widget -- it was a card inside
    // Observability and did not belong there.
    items: [
      { id: "api-keys", label: "API keys", icon: KeyRound },
      { id: "api-reference", label: "API reference", icon: BookOpen },
    ],
  },
  {
    heading: "Observability",
    product: "inference",
    // A single view — no sub-tabs (mirrors Playground): the page combines the
    // quick-link tiles and the embedded dashboard together, so there is
    // nothing left to split into a separate "Links" tab.
    items: [
      { id: "observability", label: "Dashboards", icon: BarChart3 },
      { id: "savings", label: "Savings", icon: PiggyBank },
    ],
  },
];

/** The unique sections — the single source of truth for the mount loop. */
export const SECTIONS: SectionId[] = [
  "playground",
  "deploy",
  "agents",
  "benchmark",
  "schemas",
  "review",
  "observability",
  "fleet",
  "routing",
  "evaluators",
  "api-keys",
  "home",
  "documents",
  "security",
  "workflows",
  "savings",
  "api-reference",
  "getting-started",
];

/** Default sub-view applied when a section is entered via a view-less path. */
export const DEFAULT_VIEW: Record<SectionId, string> = {
  playground: "",
  deploy: "deployments",
  agents: "catalog",
  benchmark: "run",
  schemas: "",
  review: "documents",
  observability: "",
  fleet: "",
  routing: "",
  evaluators: "",
  "api-keys": "",
  home: "",
  documents: "overview",
  security: "overview",
  workflows: "overview",
  savings: "",
  "api-reference": "",
  "getting-started": "",
};

/** Which product a section belongs to; "platform" sections keep the current product. */
export const SECTION_PRODUCT: Record<SectionId, ProductId | "platform"> = {
  playground: "inference",
  deploy: "inference",
  agents: "inference",
  benchmark: "inference",
  observability: "inference",
  fleet: "inference",
  routing: "inference",
  evaluators: "inference",
  schemas: "documents",
  review: "documents",
  documents: "documents",
  security: "security",
  workflows: "workflows",
  savings: "inference",
  "api-reference": "platform",
  "getting-started": "platform",
  home: "platform",
  "api-keys": "platform",
};

/** Product owning a section, refined by sub-view where one section serves two products. */
export function productForSection(id: SectionId, view?: string): ProductId | "platform" {
  // The review queue is shared: document review belongs to Document
  // Intelligence, agent-run review to the Agents group under Inference.
  if (id === "review" && view === "agent-runs") return "inference";
  return SECTION_PRODUCT[id];
}

/** Groups the sidebar shows for a product: its own plus the platform-wide ones. */
export function groupsForProduct(product: ProductId): NavGroup[] {
  return NAV_GROUPS.filter((g) => g.product === product || g.product === "platform");
}
