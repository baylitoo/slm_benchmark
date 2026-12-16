"use client";

import { CalendarClock, ChevronDown, ExternalLink, Mail, Webhook, Zap } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  getWorkflowTemplate,
  listSchedulesIfAvailable,
  listTemplatesIfAvailable,
  listTriggersIfAvailable,
  type WorkflowDefinitionInput,
} from "@/lib/api/workflows";
import { useAsync } from "@/lib/useAsync";
import { useI18n } from "@/lib/i18n";
import { Alert, Badge, Button, Dialog, Spinner } from "../../ui";
import { MANUAL_TRIGGER, type TriggerInfo } from "./kinds";
import { WorkflowGraphPreview } from "./WorkflowGraphPreview";

/** Templates that ship with the Builder, used while the template gallery is not available. */
export const STARTER_TEMPLATES: { id: string; title: string; summary: string; spec: WorkflowDefinitionInput }[] = [
  {
    id: "invoice-intake",
    title: "Invoice intake",
    summary: "Parse an invoice, extract its fields, then mask personal data.",
    spec: {
      name: "invoice-intake",
      description: "Parse an invoice, extract its fields, then mask personal data.",
      enabled: true,
      steps: [
        { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
        {
          id: "extract",
          kind: "extract",
          params: { schema: "invoice", model: "nuextract3", input: "{{steps.parse.output}}" },
        },
        {
          id: "anonymize",
          kind: "anonymize",
          params: { operators: "replace", reversible: true, input: "{{steps.extract.output}}" },
        },
      ],
    },
  },
  {
    id: "index-document",
    title: "Index a document",
    summary: "Parse a document, split it into chunks and embed them for search.",
    spec: {
      name: "index-document",
      description: "Parse a document, split it into chunks and embed them for search.",
      enabled: true,
      steps: [
        { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
        {
          id: "chunk",
          kind: "chunk",
          params: { strategy: "markdown", size: 512, overlap: 64, input: "{{steps.parse.output}}" },
        },
        { id: "embed", kind: "embed", params: { model: "", input: "{{steps.chunk.output}}" } },
      ],
    },
  },
];

interface TemplateEntry {
  id: string;
  title: string;
  summary: string;
  kinds: string[];
  /** Present for the built-in starters; server templates are fetched on pick. */
  spec?: WorkflowDefinitionInput;
}

/** Pick a template to start from: the server's gallery when it exists, the built-in starters otherwise. */
export function TemplateDialog({
  open,
  onClose,
  onPick,
}: {
  open: boolean;
  onClose: () => void;
  onPick: (spec: WorkflowDefinitionInput) => void;
}) {
  const { t } = useI18n();
  const gallery = useAsync(open ? "workflows:builder:templates" : "", () =>
    open ? listTemplatesIfAvailable() : Promise.resolve(null),
  );
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const entries: TemplateEntry[] =
    gallery.data && gallery.data.length > 0
      ? gallery.data.map((tpl) => ({
          id: tpl.id,
          title: tpl.title,
          summary: tpl.summary,
          kinds: tpl.step_kinds ?? [],
        }))
      : STARTER_TEMPLATES.map((tpl) => ({
          id: tpl.id,
          title: tpl.title,
          summary: tpl.summary,
          kinds: tpl.spec.steps.map((s) => s.kind),
          spec: tpl.spec,
        }));

  async function pick(entry: TemplateEntry) {
    setError(null);
    if (entry.spec) return onPick(entry.spec);
    setBusy(entry.id);
    try {
      const template = await getWorkflowTemplate(entry.id);
      onPick({ ...template.workflow, enabled: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Start from a template"
      subtitle="The template replaces the steps on the canvas. Undo brings them back."
      className="max-w-2xl"
    >
      {gallery.loading && <Spinner />}
      {error && <Alert className="mb-3">{error}</Alert>}
      <ul className="scroll-thin grid max-h-[60vh] gap-2 overflow-y-auto sm:grid-cols-2">
        {entries.map((entry) => (
          <li key={entry.id} className="flex flex-col gap-2 rounded border border-border p-3">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-foreground">{t(entry.title)}</p>
              <p className="line-clamp-2 text-xs text-muted-foreground">{t(entry.summary)}</p>
            </div>
            {entry.spec ? (
              <div className="scroll-thin max-h-40 overflow-auto">
                <WorkflowGraphPreview steps={entry.spec.steps} />
              </div>
            ) : (
              <p className="font-mono text-[11px] text-muted-foreground">
                {entry.kinds.join(" → ")}
              </p>
            )}
            <Button
              size="sm"
              variant="secondary"
              className="mt-auto self-start"
              loading={busy === entry.id}
              onClick={() => void pick(entry)}
            >
              Use template
            </Button>
          </li>
        ))}
      </ul>
    </Dialog>
  );
}

/**
 * What starts a saved workflow, for the trigger node: its first enabled
 * trigger, else its first enabled schedule, else a manual start.
 */
export function useTriggerInfo(workflow: string | null): TriggerInfo {
  const schedules = useAsync("workflows:builder:schedules", listSchedulesIfAvailable);
  const triggers = useAsync("workflows:builder:triggers", listTriggersIfAvailable);
  if (!workflow) return MANUAL_TRIGGER;
  const own = [
    ...(triggers.data ?? []).map((t) => ({ ...t, kind: String(t.kind) })),
    ...(schedules.data ?? []).map((s) => ({ ...s, kind: "schedule" })),
  ].filter((entry) => entry.workflow === workflow && entry.enabled);
  if (own.length === 0) return MANUAL_TRIGGER;
  return { kind: own[0].kind, name: own[0].name, others: own.length - 1 };
}

const TRIGGER_ICONS: Record<string, typeof Webhook> = {
  webhook: Webhook,
  email_imap: Mail,
  email_graph: Mail,
};

/**
 * What starts this workflow: its schedules and triggers, with links to the
 * pages that manage them. Renders nothing while neither API is available.
 */
export function TriggersPopover({ workflow }: { workflow: string }) {
  const { t } = useI18n();
  const schedules = useAsync("workflows:builder:schedules", listSchedulesIfAvailable);
  const triggers = useAsync("workflows:builder:triggers", listTriggersIfAvailable);
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onDown(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  if (schedules.data === null && triggers.data === null) return null;
  const ownSchedules = (schedules.data ?? []).filter((s) => s.workflow === workflow);
  const ownTriggers = (triggers.data ?? []).filter((s) => s.workflow === workflow);
  const count = ownSchedules.length + ownTriggers.length;

  return (
    <div ref={ref} className="relative">
      <Button
        size="sm"
        variant="secondary"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <Zap className="h-3.5 w-3.5" />
        Triggers
        <span className="font-mono tabular-nums text-muted-foreground">{count}</span>
        <ChevronDown className="h-3 w-3" />
      </Button>
      {open && (
        <div
          role="dialog"
          aria-label={t("Triggers")}
          className="absolute right-0 top-full z-30 mt-1 w-80 rounded border border-border bg-card p-2 shadow-elevated"
        >
          {count === 0 && (
            <p className="px-1 py-2 text-xs text-muted-foreground">
              {t("Nothing starts this workflow automatically yet. It runs when you start it, or through the API.")}
            </p>
          )}
          <ul className="space-y-1">
            {ownSchedules.map((schedule) => (
              <li key={`s-${schedule.id}`} className="flex items-center gap-2 px-1 py-1 text-xs">
                <CalendarClock className="h-3.5 w-3.5 shrink-0 text-accent" />
                <span className="min-w-0 flex-1 truncate text-foreground">{schedule.name}</span>
                <span className="shrink-0 font-mono text-muted-foreground">{schedule.cron}</span>
                {!schedule.enabled && <Badge>Disabled</Badge>}
              </li>
            ))}
            {ownTriggers.map((trigger) => {
              const Icon = TRIGGER_ICONS[trigger.kind] ?? Zap;
              return (
                <li key={`t-${trigger.id}`} className="flex items-center gap-2 px-1 py-1 text-xs">
                  <Icon className="h-3.5 w-3.5 shrink-0 text-accent" />
                  <span className="min-w-0 flex-1 truncate text-foreground">{trigger.name}</span>
                  <span className="shrink-0 font-mono text-muted-foreground">{trigger.kind}</span>
                  {!trigger.enabled && <Badge>Disabled</Badge>}
                </li>
              );
            })}
          </ul>
          <div className="mt-2 flex flex-wrap gap-3 border-t border-border px-1 pt-2 text-xs">
            {schedules.data !== null && (
              <a href="/workflows/schedules" className="inline-flex items-center gap-1 text-accent hover:underline">
                {t("Manage schedules")}
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
            {triggers.data !== null && (
              <a href="/workflows/triggers" className="inline-flex items-center gap-1 text-accent hover:underline">
                {t("Manage triggers")}
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
