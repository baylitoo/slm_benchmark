import {
  Bot,
  CalendarClock,
  Clock,
  Cloud,
  FileSearch,
  Fingerprint,
  FolderOpen,
  GitBranch,
  Layers,
  Mail,
  MessageSquare,
  ScanText,
  Scissors,
  Send,
  ShieldAlert,
  ShieldCheck,
  Webhook,
  Workflow,
  Zap,
} from "lucide-react";
import type { ComponentType } from "react";
import type { StepGroup, StepKindInfo, StepTone } from "@/lib/api/workflows";
import type { BadgeTone } from "../../ui";
import type { NodeRunStatus } from "./graph";

type Icon = ComponentType<{ className?: string }>;

const KIND_ICONS: Record<string, Icon> = {
  parse: ScanText,
  chunk: Scissors,
  embed: Layers,
  extract: FileSearch,
  pii_detect: Fingerprint,
  anonymize: ShieldCheck,
  guardrails: ShieldAlert,
  chat: MessageSquare,
  agent: Bot,
  http: Webhook,
  deliver: Send,
  condition: GitBranch,
  delay: Clock,
};

export const StartIcon: Icon = Zap;
export const TRIGGER_TONE: StepTone = "orange";

/** What starts the workflow, as the trigger node shows it. */
export interface TriggerInfo {
  /** "manual", "schedule", or a trigger kind (webhook, email_imap, s3_watch, folder_watch). */
  kind: string;
  /** Name of the schedule or trigger; absent for a manual start. */
  name?: string;
  /** How many other schedules and triggers also start the workflow. */
  others?: number;
}

export const MANUAL_TRIGGER: TriggerInfo = { kind: "manual" };

const TRIGGER_KINDS: Record<string, { label: string; icon: Icon }> = {
  manual: { label: "Manual", icon: Zap },
  schedule: { label: "Schedule", icon: CalendarClock },
  webhook: { label: "Webhook", icon: Webhook },
  email_imap: { label: "Email", icon: Mail },
  s3_watch: { label: "Bucket", icon: Cloud },
  folder_watch: { label: "Folder", icon: FolderOpen },
};

export function triggerKind(kind: string): { label: string; icon: Icon } {
  return TRIGGER_KINDS[kind] ?? { label: kind, icon: Zap };
}

export function kindIcon(kind: string): Icon {
  return KIND_ICONS[kind] ?? Workflow;
}

export const GROUP_ORDER: StepGroup[] = ["documents", "security", "models", "logic", "output"];

export const GROUP_LABELS: Record<StepGroup, string> = {
  documents: "Documents",
  security: "Security",
  models: "Models",
  logic: "Logic",
  output: "Output",
};

const CATEGORY_GROUP: Record<string, StepGroup> = {
  documents: "documents",
  security: "security",
  inference: "models",
  integration: "output",
  logic: "logic",
};

// The one styling map of the canvas: a hue per palette group. A step kind
// overrides it with the catalog's `tone`.
const GROUP_TONE: Record<StepGroup, StepTone> = {
  documents: "blue",
  security: "amber",
  models: "teal",
  output: "rose",
  logic: "violet",
};

// Only for drawings made without the step catalog (previews of a saved spec).
const KIND_TONE: Record<string, StepTone> = {
  pii_detect: "amber",
  anonymize: "amber",
  guardrails: "amber",
  chat: "teal",
  agent: "teal",
  http: "rose",
  deliver: "rose",
  condition: "violet",
  delay: "amber",
};

/** The hue of a step's icon tile: the catalog's, else the one its kind is known by. */
export function toneOf(info: StepKindInfo | undefined, kind?: string): StepTone {
  if (info) return info.tone ?? GROUP_TONE[groupOf(info)];
  return (kind && KIND_TONE[kind]) || "blue";
}

/** The palette group of a step kind; older servers only send `category`. */
export function groupOf(info: StepKindInfo): StepGroup {
  return info.group ?? CATEGORY_GROUP[info.category] ?? "documents";
}

export const RUN_STATUS_LABEL: Record<NodeRunStatus, string> = {
  queued: "Queued",
  running: "Running",
  succeeded: "Succeeded",
  failed: "Failed",
  cancelled: "Cancelled",
  skipped: "Skipped",
  simulated: "Simulated",
};

export const RUN_STATUS_TONE: Record<NodeRunStatus, BadgeTone> = {
  queued: "neutral",
  running: "info",
  succeeded: "ok",
  failed: "err",
  cancelled: "neutral",
  skipped: "neutral",
  simulated: "warn",
};

/** One or two short lines describing a step from its key params. */
export function stepSummary(
  params: Record<string, unknown>,
  info: StepKindInfo | undefined,
): string[] {
  const lines: string[] = [];
  const names = info?.params.map((p) => p.name) ?? Object.keys(params);
  const ordered = [...names].sort((a, b) => {
    const rank = (n: string) => (info?.params.find((p) => p.name === n)?.required ? 0 : 1);
    return rank(a) - rank(b);
  });
  for (const name of ordered) {
    const value = params[name];
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value) && value.length === 0) continue;
    const text = Array.isArray(value)
      ? value.join(", ")
      : typeof value === "string"
        ? value
        : JSON.stringify(value);
    lines.push(`${name}: ${text}`);
    if (lines.length === 2) break;
  }
  return lines;
}
