"use client";

import {
  AlertCircle,
  Check,
  Cloud,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  Loader2,
  MessageSquareText,
  Send,
  ShieldCheck,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AssistantRefusal,
  SECTION_LINKS,
  listAssistantModels,
  streamWorkflowAssistant,
  type AssistantAction,
  type AssistantChanges,
  type AssistantEvent,
  type AssistantMessage,
  type AssistantModelChoice,
  type AssistantModels,
  type AssistantProblem,
  type AssistantSpec,
  type AssistantPrefill,
  type AssistantTodo,
  type AssistantUsage,
} from "@/lib/api/workflow_assistant";
import type { StepKindInfo } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Alert, Badge, Button, Select, TextArea } from "../../ui";

export interface AssistantPanelProps {
  /** The canvas's current spec: sent along so a request can edit it. */
  spec: AssistantSpec | null;
  catalog: StepKindInfo[];
  onApply: (spec: AssistantSpec) => void;
  /** A proposal to overlay on the canvas, or null to clear it. */
  onPreview: (spec: AssistantSpec | null) => void;
  className?: string;
}

type Phase = Extract<AssistantEvent, { type: "status" }>;

interface Proposal {
  spec: AssistantSpec | null;
  changes: AssistantChanges | null;
  valid: boolean;
  text: string;
  todo: AssistantTodo[];
  prefilled: AssistantPrefill[];
  problems: AssistantProblem[];
  usage: AssistantUsage | null;
  error: { message: string; action: AssistantAction } | null;
  state: "streaming" | "open" | "applied" | "discarded";
}

type Turn = { role: "user"; text: string } | { role: "assistant"; proposal: Proposal };

const SUGGESTIONS = [
  "Parse a supplier invoice and extract its fields",
  "If the invoice total is above 10,000, ask for approval, else send it to the ERP",
  "Mask personal data in incoming emails, then summarize them",
  "Chunk and embed contracts so they can be searched",
];

export function choiceKey(choice: AssistantModelChoice): string {
  return choice.source === "local"
    ? `local:${choice.deployment ?? ""}`
    : `frontier:${choice.upstream}:${choice.model ?? ""}`;
}

/** Upstream names have no colon; deployment and model ids may (`qwen3:8b`). */
export function parseKey(key: string): AssistantModelChoice {
  const [source, ...rest] = key.split(":");
  if (source === "frontier") {
    const [upstream, ...model] = rest;
    return { source: "frontier", upstream, model: model.join(":") || null };
  }
  return { source: "local", deployment: rest.join(":") || null };
}

function emptyProposal(): Proposal {
  return {
    spec: null,
    changes: null,
    valid: false,
    text: "",
    todo: [],
    prefilled: [],
    problems: [],
    usage: null,
    error: null,
    state: "streaming",
  };
}

function ActionLink({ action }: { action: AssistantAction }) {
  const { t } = useI18n();
  if (!action) return null;
  return (
    <a
      href={SECTION_LINKS[action]}
      className="ml-1 inline-flex items-center gap-1 font-medium text-accent hover:underline"
    >
      {action === "catalog" ? t("Open the Catalog") : t("Open the Privacy gateway")}
      <ExternalLink className="h-3 w-3" />
    </a>
  );
}

function ChangeSummary({ changes }: { changes: AssistantChanges }) {
  const { t } = useI18n();
  const rows: [string, string[], "ok" | "err" | "info"][] = [
    [t("{count} added", { count: changes.added.length }), changes.added, "ok"],
    [t("{count} removed", { count: changes.removed.length }), changes.removed, "err"],
    [t("{count} changed", { count: changes.changed.length }), changes.changed, "info"],
  ];
  const shown = rows.filter(([, ids]) => ids.length > 0);
  if (shown.length === 0) return <p className="text-xs text-muted-foreground">{t("No changes")}</p>;
  return (
    <ul aria-label={t("Changes")} className="space-y-1 text-xs">
      {shown.map(([label, ids, tone]) => (
        <li key={label} className="flex flex-wrap items-center gap-1">
          <Badge tone={tone}>{label}</Badge>
          {ids.map((id) => (
            <code key={id} className="rounded-sm bg-muted px-1 font-mono text-[11px]">
              {id}
            </code>
          ))}
        </li>
      ))}
    </ul>
  );
}

function ProposalCard({
  proposal,
  previewing,
  onPreview,
  onApply,
  onDiscard,
}: {
  proposal: Proposal;
  previewing: boolean;
  onPreview: () => void;
  onApply: () => void;
  onDiscard: () => void;
}) {
  const { t } = useI18n();
  const modelProblems = proposal.problems.filter((p) => p.fixable === "model");
  const usage = proposal.usage;
  return (
    <div className="space-y-2 rounded border border-border bg-card p-3 text-[13px]">
      {proposal.error && (
        <Alert tone="err">
          <>
            {proposal.error.message}
            <ActionLink action={proposal.error.action} />
          </>
        </Alert>
      )}
      {proposal.text && <p className="text-foreground">{proposal.text}</p>}
      {proposal.changes && <ChangeSummary changes={proposal.changes} />}
      {proposal.prefilled.length > 0 && (
        <div>
          <p className="text-xs font-medium text-foreground">{t("Filled in for you")}</p>
          <ul className="mt-1 space-y-0.5 text-xs text-muted-foreground">
            {proposal.prefilled.map((item) => (
              <li key={`${item.step}.${item.param}`} title={t(item.reason)}>
                <code className="font-mono text-foreground">
                  {item.step}.{item.param}
                </code>{" "}
                = <code className="font-mono">{item.value}</code>
              </li>
            ))}
          </ul>
        </div>
      )}
      {proposal.todo.length > 0 && (
        <div>
          <p className="text-xs font-medium text-foreground">{t("Still to fill in")}</p>
          <ul className="mt-1 space-y-0.5 text-xs text-muted-foreground">
            {proposal.todo.map((item) => (
              <li key={`${item.step}.${item.param}`}>
                <code className="font-mono text-foreground">
                  {item.step}.{item.param}
                </code>{" "}
                {t(item.help)}
              </li>
            ))}
          </ul>
        </div>
      )}
      {modelProblems.length > 0 && (
        <div>
          <p className="flex items-center gap-1 text-xs font-medium text-red-700 dark:text-red-400">
            <AlertCircle className="h-3.5 w-3.5" />
            {t("Problems left")}
          </p>
          <ul className="mt-1 space-y-0.5 text-xs text-muted-foreground">
            {modelProblems.map((p, i) => (
              <li key={i}>
                <code className="font-mono text-foreground">{p.step ?? p.path}</code> {p.message}
              </li>
            ))}
          </ul>
        </div>
      )}
      {usage && (
        <p className="text-[11px] text-muted-foreground">
          {t("{model} · {attempts} attempts · {seconds} s", {
            model: usage.model,
            attempts: usage.attempts,
            seconds: (usage.latency_ms / 1000).toFixed(1),
          })}
          {usage.valid_first_try ? ` · ${t("valid at first try")}` : ""}
        </p>
      )}
      {proposal.spec && proposal.state === "open" && (
        <div className="flex flex-wrap gap-2 pt-1">
          <Button size="sm" variant="secondary" onClick={onPreview} aria-pressed={previewing}>
            {previewing ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            {previewing ? t("Hide preview") : t("Preview on canvas")}
          </Button>
          <Button size="sm" onClick={onApply}>
            <Check className="h-3.5 w-3.5" />
            {t("Apply")}
          </Button>
          <Button size="sm" variant="ghost" onClick={onDiscard}>
            <X className="h-3.5 w-3.5" />
            {t("Discard")}
          </Button>
        </div>
      )}
      {proposal.state === "applied" && <Badge tone="ok">{t("Applied")}</Badge>}
      {proposal.state === "discarded" && <Badge>{t("Discarded")}</Badge>}
    </div>
  );
}

/** Docked chat that drafts or edits the workflow on the canvas. */
export function AssistantPanel({ spec, catalog, onApply, onPreview, className }: AssistantPanelProps) {
  const { t } = useI18n();
  const [models, setModels] = useState<AssistantModels | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [choice, setChoice] = useState<string>("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [phase, setPhase] = useState<Phase | null>(null);
  const [previewing, setPreviewing] = useState<number | null>(null);
  const abort = useRef<AbortController | null>(null);
  const previewRef = useRef(onPreview);
  previewRef.current = onPreview;

  useEffect(() => {
    let live = true;
    listAssistantModels()
      .then((listed) => {
        if (!live) return;
        setModels(listed);
        // Never preselect a frontier model: leaving the fleet is the user's call.
        if (listed.default) setChoice(choiceKey(listed.default));
      })
      .catch((e: unknown) => live && setModelsError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
      abort.current?.abort();
      previewRef.current(null);
    };
  }, []);

  const busy = phase !== null;
  const selected = useMemo(() => (choice ? parseKey(choice) : null), [choice]);
  const kinds = useMemo(() => new Set(catalog.map((k) => k.kind)), [catalog]);

  const update = useCallback((index: number, patch: Partial<Proposal>) => {
    setTurns((all) =>
      all.map((turn, i) =>
        i === index && turn.role === "assistant"
          ? { role: "assistant", proposal: { ...turn.proposal, ...patch } }
          : turn,
      ),
    );
  }, []);

  const stopPreview = useCallback(() => {
    setPreviewing(null);
    onPreview(null);
  }, [onPreview]);

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || busy || !selected) return;
      stopPreview();
      // A discarded proposal's request is not history: the model would redo it.
      const history = turns.flatMap((turn, i): AssistantMessage[] => {
        const answer = turn.role === "user" ? turns[i + 1] : turn;
        if (answer?.role === "assistant" && answer.proposal.state === "discarded") return [];
        if (turn.role === "user") return [{ role: "user", content: turn.text }];
        return turn.proposal.text ? [{ role: "assistant", content: turn.proposal.text }] : [];
      });
      const index = turns.length + 1;
      setTurns((all) => [
        ...all,
        { role: "user", text: message },
        { role: "assistant", proposal: emptyProposal() },
      ]);
      setDraft("");
      setPhase({ type: "status", phase: "thinking" });
      const controller = new AbortController();
      abort.current = controller;
      const hasSteps = Boolean(spec && spec.steps.length > 0);
      try {
        await streamWorkflowAssistant(
          {
            messages: [...history, { role: "user", content: message }],
            current_spec: hasSteps ? spec : null,
            model: selected,
          },
          (event) => {
            if (event.type === "status") setPhase(event);
            else if (event.type === "spec")
              update(index, {
                spec: event.spec,
                changes: event.changes,
                valid: event.valid,
                prefilled: event.prefilled ?? [],
              });
            else if (event.type === "explanation") update(index, { text: event.text, todo: event.todo });
            else if (event.type === "problems") update(index, { problems: event.problems });
            else if (event.type === "usage") update(index, { usage: event });
            else if (event.type === "error")
              update(index, { error: { message: event.message, action: event.action } });
          },
          controller.signal,
        );
        update(index, { state: "open" });
      } catch (e) {
        const action = e instanceof AssistantRefusal ? e.action : null;
        update(index, {
          state: "open",
          error: { message: e instanceof Error ? e.message : String(e), action },
        });
      } finally {
        setPhase(null);
        abort.current = null;
      }
    },
    [busy, selected, spec, stopPreview, turns, update],
  );

  const statusText = !phase
    ? ""
    : phase.phase === "thinking"
      ? t("Thinking…")
      : phase.phase === "validating"
        ? t("Validating…")
        : t("Repairing ({attempt}/{max})…", { attempt: phase.attempt ?? 1, max: phase.max ?? 1 });

  const frontierSelected = selected?.source === "frontier";
  const noModel = models !== null && models.local.length === 0 && models.frontier.length === 0;

  return (
    <aside
      aria-label={t("Workflow assistant")}
      className={cn("flex h-full min-h-0 flex-col border-l border-border bg-card", className)}
    >
      <header className="space-y-2 border-b border-border p-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-foreground">
          <MessageSquareText className="h-4 w-4 text-accent" />
          {t("Workflow assistant")}
        </h2>
        <Select
          aria-label={t("Assistant model")}
          value={choice}
          onChange={(e) => setChoice(e.target.value)}
          disabled={busy || !models}
          className="h-8 text-xs"
        >
          {!models && <option value="">{t("Loading models…")}</option>}
          {models && !models.default && <option value="">{t("Pick a model")}</option>}
          {models && models.local.length > 0 && (
            <optgroup label={t("Local")}>
              {models.local.map((m) => (
                <option key={m.deployment} value={choiceKey({ source: "local", deployment: m.deployment })}>
                  {m.deployment}
                  {m.recommended ? ` (${t("default")})` : ""}
                </option>
              ))}
            </optgroup>
          )}
          {models && models.frontier.length > 0 && (
            <optgroup label={t("Frontier")}>
              {models.frontier.map((m) => (
                <option
                  key={`${m.upstream}:${m.model}`}
                  value={choiceKey({ source: "frontier", upstream: m.upstream, model: m.model })}
                >
                  {m.model} · {m.upstream}
                </option>
              ))}
            </optgroup>
          )}
        </Select>
        <p className="flex items-start gap-1.5 text-[11px] text-muted-foreground">
          {frontierSelected ? (
            <ShieldCheck className="mt-px h-3.5 w-3.5 shrink-0" />
          ) : selected ? (
            <Cpu className="mt-px h-3.5 w-3.5 shrink-0" />
          ) : (
            <Cloud className="mt-px h-3.5 w-3.5 shrink-0" />
          )}
          {frontierSelected
            ? t("Frontier requests go through the privacy gateway: personal data is masked before it leaves.")
            : t("Runs on your own serving fleet. Frontier models go through the privacy gateway.")}
        </p>
        {modelsError && <Alert tone="err">{modelsError}</Alert>}
        {models?.default_error && (
          <Alert tone={noModel ? "err" : "info"}>
            <>
              {t(models.default_error)}
              <ActionLink action="catalog" />
              {noModel && <ActionLink action="gateway" />}
            </>
          </Alert>
        )}
      </header>

      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3" aria-live="polite">
        {turns.length === 0 && (
          <div className="space-y-2">
            <p className="text-xs text-muted-foreground">
              {spec && spec.steps.length > 0
                ? t("Describe a change to this workflow, or a new one.")
                : t("Describe the workflow you need. The assistant drafts it on the canvas.")}
            </p>
            <div className="flex flex-col gap-1.5">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  disabled={!selected || busy}
                  onClick={() => void send(t(s))}
                  className="rounded border border-border px-2.5 py-1.5 text-left text-xs text-foreground transition hover:border-accent/40 hover:bg-accent/5 disabled:opacity-50"
                >
                  {t(s)}
                </button>
              ))}
            </div>
          </div>
        )}
        {turns.map((turn, i) =>
          turn.role === "user" ? (
            <p
              key={i}
              className="ml-6 rounded border border-border bg-muted/50 px-2.5 py-1.5 text-[13px] text-foreground"
            >
              {turn.text}
            </p>
          ) : turn.proposal.state === "streaming" && !turn.proposal.spec && !turn.proposal.error ? null : (
            <ProposalCard
              key={i}
              proposal={turn.proposal}
              previewing={previewing === i}
              onPreview={() => {
                if (previewing === i) stopPreview();
                else if (turn.proposal.spec) {
                  setPreviewing(i);
                  onPreview(turn.proposal.spec);
                }
              }}
              onApply={() => {
                if (!turn.proposal.spec) return;
                stopPreview();
                onApply(turn.proposal.spec);
                update(i, { state: "applied" });
              }}
              onDiscard={() => {
                stopPreview();
                update(i, { state: "discarded" });
              }}
            />
          ),
        )}
        {busy && (
          <p role="status" className="flex items-center gap-2 text-xs text-muted-foreground">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {statusText}
          </p>
        )}
      </div>

      <form
        className="flex items-end gap-2 border-t border-border p-3"
        onSubmit={(e) => {
          e.preventDefault();
          void send(draft);
        }}
      >
        <TextArea
          aria-label={t("Describe the workflow")}
          value={draft}
          rows={2}
          placeholder={t("e.g. extract invoices and send totals above 10k for approval")}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void send(draft);
            }
          }}
          className="min-h-0 flex-1 resize-none text-[13px]"
        />
        <Button
          type="submit"
          size="sm"
          aria-label={t("Send")}
          disabled={busy || !draft.trim() || !selected || kinds.size === 0}
        >
          <Send className="h-3.5 w-3.5" />
        </Button>
      </form>
    </aside>
  );
}
