"use client";

import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Circle,
  CircleSlash,
  History,
  Loader2,
  Minus,
  XCircle,
} from "lucide-react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";
import {
  ACTIVE_RUN_STATUSES,
  cancelWorkflowRun,
  getWorkflowRun,
  listWorkflowRuns,
  type WorkflowRun,
  type WorkflowRunStatus,
  type WorkflowStepResult,
  type WorkflowStepStatus,
} from "@/lib/api/workflow_runs";
import { Alert, Badge, Button, Checkbox, Select, Sheet, TextInput, type BadgeTone } from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { Toolbar } from "../patterns/Toolbar";
import { ResultLine } from "../patterns/ResultLine";
import { Table, type Column } from "../patterns/Table";
import { fromSpec, runOverlay, type NodeRunStatus } from "./builder/graph";
import { WorkflowGraphPreview, type PreviewStep } from "./builder/WorkflowGraphPreview";
import { useWorkflowSteps } from "./WorkflowTargetPreview";

const STATUS_TONES: Record<WorkflowStepStatus, BadgeTone> = {
  queued: "neutral",
  running: "info",
  succeeded: "ok",
  failed: "err",
  cancelled: "warn",
  skipped: "neutral",
};

const STATUSES: WorkflowRunStatus[] = ["queued", "running", "succeeded", "failed", "cancelled"];

function isActive(status: WorkflowRunStatus): boolean {
  return ACTIVE_RUN_STATUSES.includes(status);
}

export function formatDuration(start?: string | null, end?: string | null): string {
  if (!start) return "—";
  const ms = (end ? Date.parse(end) : Date.now()) - Date.parse(start);
  if (!Number.isFinite(ms) || ms < 0) return "—";
  if (ms < 1000) return `${ms} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  const minutes = Math.floor(ms / 60_000);
  return `${minutes}m ${Math.round((ms % 60_000) / 1000)}s`;
}

function formatWhen(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function StatusBadge({ status }: { status: WorkflowStepStatus }) {
  return <Badge tone={STATUS_TONES[status] ?? "neutral"}>{status}</Badge>;
}

function isSimulated(step: WorkflowStepResult): boolean {
  const output = step.output as { simulated?: unknown } | null | undefined;
  return step.status === "skipped" && output?.simulated === true;
}

/**
 * Whether the saved definition can stand for what a run executed: it has not
 * been edited since the run started and holds every step the run reported.
 * The run record keeps no copy of its spec, so anything else is a guess.
 */
export function definitionMatchesRun(
  run: Pick<WorkflowRun, "created_at" | "steps">,
  steps: PreviewStep[],
  updatedAt: string | null,
): boolean {
  if (updatedAt) {
    const edited = Date.parse(updatedAt);
    const started = Date.parse(run.created_at);
    if (!Number.isFinite(edited) || !Number.isFinite(started) || edited > started) return false;
  }
  const ids = new Set(steps.map((step) => step.id));
  return run.steps.every((step) => ids.has(step.id));
}

/**
 * Status of every step to draw for a run. With the saved definition, steps the
 * executor never reported are derived (queued, running, skipped); without it
 * the graph is the reported steps in order.
 */
export function runPreview(
  run: WorkflowRun,
  definition: PreviewStep[] | null,
): { steps: PreviewStep[]; statuses: Record<string, NodeRunStatus> } {
  const steps = definition ?? run.steps.map((step) => ({ id: step.id, kind: "" }));
  const statuses: Record<string, NodeRunStatus> = {};
  if (definition) {
    const overlay = runOverlay(fromSpec({ steps: definition as never }), run);
    for (const [id, state] of Object.entries(overlay)) statuses[id] = state.status;
  }
  for (const step of run.steps) {
    statuses[step.id] = isSimulated(step) ? "simulated" : step.status;
  }
  return { steps, statuses };
}

export function Runs({ active }: { active: boolean }) {
  const { t } = useI18n();
  const [workflow, setWorkflow] = useState("");
  const [status, setStatus] = useState<WorkflowRunStatus | "">("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [includeDryRuns, setIncludeDryRuns] = useState(false);

  const runs = usePolling(
    () => listWorkflowRuns({ workflow: workflow.trim() || undefined, status, includeDryRuns }),
    4000,
    active,
  );
  const { refresh } = runs;
  useEffect(() => {
    refresh();
  }, [workflow, status, includeDryRuns, refresh]);

  const rows = runs.data ?? [];
  const running = rows.filter((r) => isActive(r.status)).length;

  const columns: Column<WorkflowRun>[] = useMemo(
    () => [
      {
        key: "status",
        header: "Status",
        render: (r) => <StatusBadge status={r.status} />,
        sortAccessor: (r) => r.status,
      },
      {
        key: "workflow",
        header: "Workflow",
        render: (r) => (
          <span className="inline-flex items-center gap-2">
            <span className="font-medium text-foreground">{r.workflow}</span>
            {r.dry_run && <Badge tone="neutral">Test run</Badge>}
          </span>
        ),
        sortAccessor: (r) => r.workflow,
      },
      {
        key: "trigger",
        header: "Trigger",
        render: (r) => <span className="text-muted-foreground">{t(r.trigger)}</span>,
        sortAccessor: (r) => r.trigger,
      },
      {
        key: "steps",
        header: "Steps",
        render: (r) => (
          <span className="tabular-nums text-muted-foreground">
            {r.steps.filter((s) => s.status === "succeeded").length}/{r.steps.length}
          </span>
        ),
      },
      {
        key: "duration",
        header: "Duration",
        render: (r) => (
          <span className="tabular-nums">{formatDuration(r.created_at, r.finished_at)}</span>
        ),
      },
      {
        key: "created",
        header: "Created",
        render: (r) => <span className="text-muted-foreground">{formatWhen(r.created_at)}</span>,
        sortAccessor: (r) => r.created_at,
      },
    ],
    [t],
  );

  const filtered = Boolean(workflow || status || includeDryRuns);

  return (
    <div>
      <PageHeader
        title="Runs"
        subtitle="Every workflow run, step by step. Click a run to see each step's output and errors."
      />
      <Toolbar
        onReset={() => {
          setWorkflow("");
          setStatus("");
          setIncludeDryRuns(false);
        }}
        resetDisabled={!filtered}
      >
        <TextInput
          value={workflow}
          onChange={(e) => setWorkflow(e.target.value)}
          placeholder="Workflow name"
          aria-label="Filter by workflow"
          className="h-8 w-56"
        />
        <Select
          value={status}
          onChange={(e) => setStatus(e.target.value as WorkflowRunStatus | "")}
          aria-label="Filter by status"
          className="h-8 w-44"
        >
          <option value="">All statuses</option>
          {STATUSES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </Select>
        <Checkbox
          label="Include test runs"
          checked={includeDryRuns}
          onChange={(e) => setIncludeDryRuns(e.target.checked)}
        />
        {running > 0 && (
          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {running} {t("in progress")}
          </span>
        )}
      </Toolbar>
      <ResultLine
        shown={rows.length}
        total={rows.length}
        noun="runs"
        onFetch={refresh}
        fetching={runs.refreshing}
      />
      <Table
        columns={columns}
        rows={runs.data}
        getRowKey={(r) => r.id}
        loading={runs.loading}
        error={runs.error}
        onRowClick={(r) => setSelectedId(r.id)}
        emptyLabel={filtered ? "No runs match these filters" : "No workflow runs yet"}
        emptyDescription={
          filtered
            ? "Reset the filters to see every run."
            : "Start a workflow from the Builder or POST /v1/workflows/{name}/runs; its runs show up here."
        }
        emptyIcon={<History className="h-5 w-5" />}
      />
      <RunSheet
        runId={selectedId}
        fallback={rows.find((r) => r.id === selectedId) ?? null}
        active={active}
        onClose={() => setSelectedId(null)}
        onChanged={refresh}
      />
    </div>
  );
}

function RunSheet({
  runId,
  fallback,
  active,
  onClose,
  onChanged,
}: {
  runId: string | null;
  fallback: WorkflowRun | null;
  active: boolean;
  onClose: () => void;
  onChanged: () => void;
}) {
  const { t } = useI18n();
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Poll the open run only while it can still change.
  const [known, setKnown] = useState<WorkflowRunStatus | null>(null);
  const detail = usePolling(
    () => (runId ? getWorkflowRun(runId) : Promise.resolve(null)),
    2000,
    active && runId !== null && (known === null || isActive(known)),
  );
  const { refresh } = detail;
  useEffect(() => {
    setError(null);
    setKnown(null);
    if (runId) refresh();
  }, [runId, refresh]);

  const run = detail.data && detail.data.id === runId ? detail.data : fallback;
  const runStatus = run?.status ?? null;
  const definition = useWorkflowSteps(run?.workflow ?? null);
  const executed =
    run && definition?.status === "ready" &&
    definitionMatchesRun(run, definition.steps, definition.updatedAt)
      ? definition.steps
      : null;
  const preview = useMemo(
    () => (run && definition && definition.status !== "loading" ? runPreview(run, executed) : null),
    [run, definition, executed],
  );
  useEffect(() => {
    if (runStatus) setKnown(runStatus);
  }, [runStatus]);

  async function cancel() {
    if (!run) return;
    setCancelling(true);
    setError(null);
    try {
      await cancelWorkflowRun(run.id);
      refresh();
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setCancelling(false);
    }
  }

  return (
    <Sheet open={runId !== null} onClose={onClose}>
      {run && (
        <div className="space-y-5">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h2 className="truncate text-base font-semibold text-foreground">{run.workflow}</h2>
              <p className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                {run.id}
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {run.dry_run && <Badge tone="neutral">Test run</Badge>}
              <StatusBadge status={run.status} />
              {isActive(run.status) && (
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  loading={cancelling}
                  onClick={() => void cancel()}
                >
                  Cancel run
                </Button>
              )}
            </div>
          </div>
          {error && <Alert tone="err">{error}</Alert>}

          <dl className="grid grid-cols-3 gap-3 rounded-lg border border-border bg-card p-3 text-xs">
            <div>
              <dt className="text-muted-foreground">{t("Trigger")}</dt>
              <dd className="mt-0.5 text-foreground">{t(run.trigger)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">{t("Duration")}</dt>
              <dd className="mt-0.5 tabular-nums text-foreground">
                {formatDuration(run.created_at, run.finished_at)}
              </dd>
            </div>
            <div>
              <dt className="text-muted-foreground">{t("Created")}</dt>
              <dd className="mt-0.5 text-foreground">{formatWhen(run.created_at)}</dd>
            </div>
          </dl>

          <JsonBlock label="Input" value={run.input} />

          {preview && preview.steps.length > 0 && (
            <section>
              <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                {t("Graph")}
              </h3>
              <div className="scroll-thin overflow-x-auto rounded border border-border bg-muted/30 p-3">
                <WorkflowGraphPreview steps={preview.steps} statuses={preview.statuses} />
              </div>
              {!executed && (
                <p className="mt-1.5 text-xs text-muted-foreground">
                  {t(
                    "Drawn from the steps this run reported: the saved workflow is missing or was edited after this run.",
                  )}
                </p>
              )}
            </section>
          )}

          <section>
            <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
              {t("Steps")}
            </h3>
            {run.steps.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                {isActive(run.status) ? t("Waiting for the first step…") : t("No steps ran.")}
              </p>
            ) : (
              <ol>
                {run.steps.map((step, i) => (
                  <StepItem key={step.id} step={step} last={i === run.steps.length - 1} />
                ))}
              </ol>
            )}
          </section>
        </div>
      )}
    </Sheet>
  );
}

const STEP_ICONS: Record<WorkflowStepStatus, typeof Circle> = {
  queued: Circle,
  running: Loader2,
  succeeded: CheckCircle2,
  failed: XCircle,
  cancelled: CircleSlash,
  skipped: Minus,
};

const STEP_ICON_TONES: Record<WorkflowStepStatus, string> = {
  queued: "text-muted-foreground",
  running: "text-accent animate-spin",
  succeeded: "text-emerald-600 dark:text-emerald-400",
  failed: "text-rose-600 dark:text-rose-400",
  cancelled: "text-amber-600 dark:text-amber-400",
  skipped: "text-muted-foreground",
};

function StepItem({ step, last }: { step: WorkflowStepResult; last: boolean }) {
  const { t } = useI18n();
  const Icon = STEP_ICONS[step.status] ?? Circle;
  const simulated = isSimulated(step);
  return (
    <li className="relative flex gap-3 pb-4">
      {!last && <span className="absolute left-[9px] top-6 h-full w-px bg-border" aria-hidden />}
      <Icon className={cn("relative mt-0.5 h-5 w-5 shrink-0", STEP_ICON_TONES[step.status])} />
      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="flex min-w-0 items-center gap-2">
            <span className="truncate font-mono text-sm text-foreground">{step.id}</span>
            {step.status === "skipped" && (
              <Badge tone={simulated ? "info" : "neutral"}>
                {simulated ? "simulated" : "skipped"}
              </Badge>
            )}
          </span>
          {step.status !== "skipped" && (
            <span className="text-xs tabular-nums text-muted-foreground">
              {formatDuration(step.started_at, step.finished_at)}
            </span>
          )}
        </div>
        {step.status === "skipped" && (
          <p className="text-xs text-muted-foreground">
            {step.reason ?? t("This step did not run.")}
          </p>
        )}
        {step.error && <Alert tone="err">{step.error}</Alert>}
        {step.output !== undefined && step.output !== null && (
          <JsonBlock label="Output" value={step.output} />
        )}
      </div>
    </li>
  );
}

function JsonBlock({ label, value }: { label: string; value: unknown }) {
  const { t } = useI18n();
  return (
    <details className="rounded-md border border-border bg-muted/30">
      <summary className="cursor-pointer select-none px-3 py-1.5 text-xs font-medium text-muted-foreground hover:text-foreground">
        {t(label)}
      </summary>
      <pre className="scroll-thin max-h-80 overflow-auto border-t border-border px-3 py-2 font-mono text-[11px] leading-relaxed text-foreground">
        {JSON.stringify(value, null, 2)}
      </pre>
    </details>
  );
}
