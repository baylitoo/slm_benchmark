import {
  Bot,
  FileSearch,
  Fingerprint,
  Layers,
  MessageSquare,
  Play,
  ScanText,
  Scissors,
  Send,
  ShieldAlert,
  ShieldCheck,
  Workflow,
} from "lucide-react";
import type { ComponentType } from "react";
import type { StepGroup, StepKindInfo } from "@/lib/api/workflows";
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
  http: Send,
};

export const StartIcon: Icon = Play;

export function kindIcon(kind: string): Icon {
  return KIND_ICONS[kind] ?? Workflow;
}

export const GROUP_ORDER: StepGroup[] = ["documents", "security", "models", "output"];

export const GROUP_LABELS: Record<StepGroup, string> = {
  documents: "Documents",
  security: "Security",
  models: "Models",
  output: "Output",
};

const CATEGORY_GROUP: Record<string, StepGroup> = {
  documents: "documents",
  security: "security",
  inference: "models",
  integration: "output",
};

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
