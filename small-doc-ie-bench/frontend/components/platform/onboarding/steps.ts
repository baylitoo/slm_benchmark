import type { StepDetection, StepId } from "@/lib/api/onboarding";

export type TryKind = "chat" | "parse" | "pii";

export interface StepDef {
  id: StepId;
  product: "Platform" | "Inference" | "Document Intelligence" | "AI Security" | "Workflows";
  title: string;
  why: string;
  action: { label: string; href: string };
  /** Inline mini-action shown under the row. */
  tryKind?: TryKind;
  docs: string;
}

/** Where the platform docs live: docs/platform on the default branch. */
export const DOCS_BASE = "https://github.com/baylitoo/slm_benchmark/blob/master/small-doc-ie-bench/docs/platform";
export const DOCS = {
  auth: `${DOCS_BASE}/api-auth.md`,
  inference: `${DOCS_BASE}/inference.md`,
  documents: `${DOCS_BASE}/documents.md`,
  security: `${DOCS_BASE}/security.md`,
  workflows: `${DOCS_BASE}/workflows.md`,
};

export const STEPS: StepDef[] = [
  {
    id: "api-key",
    product: "Platform",
    title: "Configure an API key",
    why: "Every platform call is authenticated and attributed to a key.",
    action: { label: "Manage keys", href: "/api-keys" },
    docs: DOCS.auth,
  },
  {
    id: "model",
    product: "Inference",
    title: "Deploy a model",
    why: "Chat, extraction and model-based detection all run on your own deployments.",
    action: { label: "Open Catalog", href: "/deploy/catalog" },
    docs: DOCS.inference,
  },
  {
    id: "chat",
    product: "Inference",
    title: "Send a first chat request",
    why: "Confirms the OpenAI-compatible endpoint answers end to end.",
    action: { label: "Open Playground", href: "/playground" },
    tryKind: "chat",
    docs: DOCS.inference,
  },
  {
    id: "parse",
    product: "Document Intelligence",
    title: "Parse a first document",
    why: "Parsing turns PDFs and scans into text every other document step builds on.",
    action: { label: "Open Parse", href: "/documents/parse" },
    tryKind: "parse",
    docs: DOCS.documents,
  },
  {
    id: "pii",
    product: "AI Security",
    title: "Run a first PII detection",
    why: "Find personal data before it reaches a model, a log or a partner.",
    action: { label: "Open PII detection", href: "/security/pii" },
    tryKind: "pii",
    docs: DOCS.security,
  },
  {
    id: "workflow",
    product: "Workflows",
    title: "Save a workflow",
    why: "A saved workflow chains parse, extract and anonymize steps into one call.",
    action: { label: "Open Builder", href: "/workflows/builder" },
    docs: DOCS.workflows,
  },
  {
    id: "workflow-run",
    product: "Workflows",
    title: "Run a workflow",
    why: "Every run is recorded with per-step status, so you can audit what happened.",
    action: { label: "Open Runs", href: "/workflows/runs" },
    docs: DOCS.workflows,
  },
  {
    id: "schedule",
    product: "Workflows",
    title: "Schedule a workflow",
    why: "Schedules run a workflow on a cron, without anyone pressing a button.",
    action: { label: "Open Schedules", href: "/workflows/schedules" },
    docs: DOCS.workflows,
  },
];

export interface Progress {
  done: number;
  /** Steps that can be checked on this server; unknown ones are left out. */
  total: number;
  pct: number;
}

export function computeProgress(steps: Partial<Record<StepId, StepDetection>>): Progress {
  const known = Object.values(steps).filter((s): s is StepDetection => !!s && s.status !== "unknown");
  const done = known.filter((s) => s.status === "done").length;
  const total = known.length;
  return { done, total, pct: total ? Math.round((done / total) * 100) : 0 };
}

// ---------------------------------------------------------------------------
// Local persistence
// ---------------------------------------------------------------------------

const STORAGE_KEY = "adbi:getting-started";

export interface StoredOnboarding {
  /** Steps completed through an inline try here, with an ISO timestamp. */
  done: Partial<Record<StepId, string>>;
  hideCompleted: boolean;
}

export function loadOnboarding(): StoredOnboarding {
  const empty: StoredOnboarding = { done: {}, hideCompleted: false };
  if (typeof window === "undefined") return empty;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return empty;
    const parsed = JSON.parse(raw) as Partial<StoredOnboarding>;
    return {
      done: parsed.done && typeof parsed.done === "object" ? parsed.done : {},
      hideCompleted: parsed.hideCompleted === true,
    };
  } catch {
    return empty;
  }
}

export function saveOnboarding(state: StoredOnboarding): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Storage unavailable: progress is still re-detected on the next visit.
  }
}

export interface RecommendedModel {
  name: string;
  use: string;
  /** Lower-case fragment matched against live deployment names. */
  match: string;
}

export const RECOMMENDED_MODELS: RecommendedModel[] = [
  { name: "LFM2.5-350M", use: "Chat and agents on CPU", match: "lfm2.5" },
  { name: "NuExtract3", use: "Structured extraction from documents", match: "nuextract" },
  { name: "GLiNER2 PII (multilingual)", use: "Model-based PII detection", match: "gliner" },
];
