"use client";

import { AlertCircle, AlertTriangle, CheckCircle2, ChevronDown, ChevronUp } from "lucide-react";
import { useEffect, useState } from "react";
import type { BuilderRun } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Alert, Badge, Button, StatusDot, TextArea } from "../../ui";
import {
  durationMs,
  formatDuration,
  parseSpecJson,
  toCompactText,
  toSpec,
  topoOrder,
  type BuilderDoc,
  type NodeRunState,
  type Problem,
} from "./graph";
import { RUN_STATUS_LABEL, RUN_STATUS_TONE } from "./kinds";

export type DockTab = "problems" | "run" | "history" | "json" | "text";

function preview(value: unknown): string {
  if (value === undefined || value === null) return "";
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > 140 ? `${text.slice(0, 137)}...` : text;
}

/** Problems, each one a button that selects the node it concerns. */
export function ProblemsPanel({
  problems,
  onFocus,
}: {
  problems: Problem[];
  onFocus: (problem: Problem) => void;
}) {
  const { t } = useI18n();
  if (problems.length === 0) {
    return (
      <p className="flex items-center gap-2 p-3 text-xs text-muted-foreground">
        <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
        {t("No problems: this workflow can be saved and run.")}
      </p>
    );
  }
  const sorted = [...problems].sort(
    (a, b) => Number(a.level === "warning") - Number(b.level === "warning"),
  );
  return (
    <ul aria-label={t("Problems")} className="divide-y divide-border">
      {sorted.map((problem, index) => (
        <li key={index}>
          <button
            type="button"
            onClick={() => onFocus(problem)}
            className="flex w-full items-start gap-2 px-3 py-1.5 text-left text-xs transition hover:bg-muted"
          >
            {problem.level === "error" ? (
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600 dark:text-red-400" />
            ) : (
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            )}
            <span className="min-w-0 flex-1 text-foreground">{t(problem.message, problem.vars)}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

/** One row per step for the run shown on the canvas: status, duration, output or the reason it did not run. */
export function RunPanel({
  doc,
  run,
  overlay,
  dryRun,
  onPick,
}: {
  doc: BuilderDoc;
  run: BuilderRun | null;
  overlay: Record<string, NodeRunState> | null;
  dryRun: boolean;
  onPick: (stepId: string) => void;
}) {
  const { t } = useI18n();
  if (!run || !overlay) {
    return (
      <p className="p-3 text-xs text-muted-foreground">
        {t("No run yet. Test runs the workflow as it is on the canvas; Run starts the saved version.")}
      </p>
    );
  }
  const { order, cyclic } = topoOrder(doc.steps);
  const total = durationMs(run.created_at, run.finished_at);
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-1.5 text-xs">
        <Badge tone={RUN_STATUS_TONE[run.status]}>{RUN_STATUS_LABEL[run.status]}</Badge>
        <span className="font-mono text-muted-foreground">{run.id}</span>
        {total !== null && (
          <span className="text-muted-foreground">
            {t("Total: {duration}", { duration: formatDuration(total) })}
          </span>
        )}
        {dryRun && <Badge tone="warn">Dry run: external writes simulated</Badge>}
      </div>
      <table className="w-full text-left text-xs">
        <tbody className="divide-y divide-border">
          {[...order, ...cyclic].map((id) => {
            const state = overlay[id];
            const step = doc.steps.find((s) => s.id === id);
            if (!state || !step) return null;
            return (
              <tr
                key={id}
                onClick={() => onPick(id)}
                data-testid={`run-row-${id}`}
                className="cursor-pointer transition hover:bg-muted"
              >
                <td className="whitespace-nowrap px-3 py-1.5">
                  <span className="inline-flex items-center gap-1.5">
                    <StatusDot tone={RUN_STATUS_TONE[state.status]} pulse={state.status === "running"} />
                    {t(RUN_STATUS_LABEL[state.status])}
                  </span>
                </td>
                <td className="whitespace-nowrap px-2 py-1.5 font-mono text-foreground">{id}</td>
                <td className="whitespace-nowrap px-2 py-1.5 text-right font-mono tabular-nums text-muted-foreground">
                  {formatDuration(state.durationMs)}
                </td>
                <td className="w-full max-w-0 truncate px-3 py-1.5 text-muted-foreground">
                  {state.error ? (
                    <span className="text-red-700 dark:text-red-400">{state.error}</span>
                  ) : state.reason ? (
                    t(state.reason)
                  ) : (
                    <span className="font-mono">{preview(state.output)}</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function HistoryPanel({
  runs,
  currentId,
  onReplay,
}: {
  runs: BuilderRun[];
  currentId: string | null;
  onReplay: (run: BuilderRun) => void;
}) {
  const { t } = useI18n();
  if (runs.length === 0) {
    return <p className="p-3 text-xs text-muted-foreground">{t("This workflow has not run yet.")}</p>;
  }
  return (
    <ul aria-label={t("Runs of this workflow")} className="divide-y divide-border">
      {runs.map((run) => (
        <li key={run.id}>
          <button
            type="button"
            onClick={() => onReplay(run)}
            title={t("Show this run on the canvas")}
            className={cn(
              "flex w-full items-center gap-3 px-3 py-1.5 text-left text-xs transition hover:bg-muted",
              run.id === currentId && "bg-muted",
            )}
          >
            <Badge tone={RUN_STATUS_TONE[run.status]}>{RUN_STATUS_LABEL[run.status]}</Badge>
            <span className="font-mono text-foreground">{run.id}</span>
            <span className="text-muted-foreground">{t(run.trigger)}</span>
            <span className="ml-auto font-mono tabular-nums text-muted-foreground">
              {formatDuration(durationMs(run.created_at, run.finished_at))}
            </span>
            <span className="text-muted-foreground">
              {new Date(run.created_at).toLocaleString()}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function JsonPanel({ doc, onApply }: { doc: BuilderDoc; onApply: (next: BuilderDoc) => void }) {
  const { t } = useI18n();
  const canonical = JSON.stringify(toSpec(doc), null, 2);
  const [text, setText] = useState(canonical);
  const [error, setError] = useState<string | null>(null);
  const [edited, setEdited] = useState(false);
  useEffect(() => {
    if (!edited) setText(canonical);
  }, [canonical, edited]);

  function apply() {
    const parsed = parseSpecJson(text);
    if (!parsed.doc) {
      setError(parsed.error);
      return;
    }
    setError(null);
    setEdited(false);
    onApply(parsed.doc);
  }

  return (
    <div className="flex h-full flex-col gap-2 p-2">
      <TextArea
        value={text}
        aria-label="Workflow JSON"
        spellCheck={false}
        onChange={(e) => {
          setText(e.target.value);
          setEdited(true);
        }}
        className="min-h-0 flex-1 resize-none font-mono text-[11px] leading-4"
      />
      <div className="flex items-center gap-2">
        <Button size="sm" variant="secondary" disabled={!edited} onClick={apply}>
          Apply to canvas
        </Button>
        {edited && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setEdited(false);
              setError(null);
            }}
          >
            Discard edits
          </Button>
        )}
        {error ? (
          <Alert tone="err" className="py-1">
            {error}
          </Alert>
        ) : (
          <span className="text-xs text-muted-foreground">
            {t("The exact definition that is saved. Edit it, or paste one, then apply.")}
          </span>
        )}
      </div>
    </div>
  );
}

/** The panel under the canvas: problems, the current run, run history and the text forms of the workflow. */
export function BottomDock({
  tab,
  onTab,
  open,
  onToggle,
  doc,
  problems,
  onFocusProblem,
  run,
  overlay,
  dryRun,
  onPickStep,
  history,
  onReplay,
  onApplyJson,
}: {
  tab: DockTab;
  onTab: (tab: DockTab) => void;
  open: boolean;
  onToggle: () => void;
  doc: BuilderDoc;
  problems: Problem[];
  onFocusProblem: (problem: Problem) => void;
  run: BuilderRun | null;
  overlay: Record<string, NodeRunState> | null;
  dryRun: boolean;
  onPickStep: (stepId: string) => void;
  /** null hides the tab: the runs API is not available. */
  history: BuilderRun[] | null;
  onReplay: (run: BuilderRun) => void;
  onApplyJson: (next: BuilderDoc) => void;
}) {
  const { t } = useI18n();
  const errors = problems.filter((p) => p.level === "error").length;
  const tabs: { id: DockTab; label: string; count?: number }[] = [
    { id: "problems", label: "Problems", count: problems.length },
    { id: "run", label: "Run" },
    ...(history ? [{ id: "history" as const, label: "History", count: history.length }] : []),
    { id: "json", label: "JSON" },
    { id: "text", label: "Text" },
  ];
  return (
    <section
      aria-label={t("Details")}
      className={cn("flex shrink-0 flex-col border-t border-border bg-card", open ? "h-56" : "h-8")}
    >
      <div role="tablist" className="flex h-8 shrink-0 items-center gap-1 border-b border-border px-2">
        {tabs.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={open && tab === item.id}
            onClick={() => {
              onTab(item.id);
              if (!open) onToggle();
            }}
            className={cn(
              "inline-flex h-8 items-center gap-1.5 border-b-2 px-2 text-xs transition",
              open && tab === item.id
                ? "border-accent font-medium text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {t(item.label)}
            {item.count !== undefined && item.count > 0 && (
              <span
                className={cn(
                  "rounded-sm px-1 font-mono text-[10px] tabular-nums",
                  item.id === "problems" && errors > 0
                    ? "bg-red-600/10 text-red-700 dark:text-red-400"
                    : "bg-muted text-muted-foreground",
                )}
              >
                {item.count}
              </span>
            )}
          </button>
        ))}
        <button
          type="button"
          onClick={onToggle}
          aria-label={t(open ? "Collapse panel" : "Expand panel")}
          className="ml-auto grid h-6 w-6 place-items-center rounded text-muted-foreground hover:bg-muted hover:text-foreground"
        >
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronUp className="h-3.5 w-3.5" />}
        </button>
      </div>
      {open && (
        <div role="tabpanel" className="scroll-thin min-h-0 flex-1 overflow-auto">
          {tab === "problems" && <ProblemsPanel problems={problems} onFocus={onFocusProblem} />}
          {tab === "run" && (
            <RunPanel doc={doc} run={run} overlay={overlay} dryRun={dryRun} onPick={onPickStep} />
          )}
          {tab === "history" && history && (
            <HistoryPanel runs={history} currentId={run?.id ?? null} onReplay={onReplay} />
          )}
          {tab === "json" && <JsonPanel doc={doc} onApply={onApplyJson} />}
          {tab === "text" && (
            <pre className="p-3 font-mono text-[11px] leading-5 text-foreground">
              {toCompactText(doc)}
            </pre>
          )}
        </div>
      )}
    </section>
  );
}
