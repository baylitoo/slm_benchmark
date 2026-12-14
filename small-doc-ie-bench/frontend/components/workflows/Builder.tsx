"use client";

import { Copy, LayoutTemplate, Plus, Trash2, Workflow } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createWorkflowDefinition,
  deleteWorkflowDefinition,
  getWorkflowDefinition,
  listWorkflowDefinitions,
  listWorkflowRunsIfAvailable,
  listWorkflowStepKinds,
  type BuilderRun,
  type WorkflowDefinition,
  type WorkflowDefinitionInput,
} from "@/lib/api/workflows";
import { useAsync } from "@/lib/useAsync";
import { useI18n } from "@/lib/i18n";
import { PageHeader } from "../patterns/PageHeader";
import { ResultLine } from "../patterns/ResultLine";
import { Table, type Column } from "../patterns/Table";
import { Alert, Badge, Button, Dialog, IconButton } from "../ui";
import { EMPTY_DOC, toSpec } from "./builder/graph";
import { TemplateDialog } from "./builder/HeaderExtras";
import { RUN_STATUS_LABEL, RUN_STATUS_TONE } from "./builder/kinds";
import { AssistantPanel } from "./builder/AssistantPanel";
import { WorkflowCanvasEditor } from "./builder/WorkflowCanvasEditor";

const QUERY_KEY = "workflow";
const NEW = "new";

type Editing = { spec: WorkflowDefinitionInput; version: number | null; key: number } | null;

function readQuery(): string | null {
  if (typeof window === "undefined") return null;
  return new URLSearchParams(window.location.search).get(QUERY_KEY);
}

/** Keeps the open workflow in the query string, so a refresh reopens it. */
function writeQuery(name: string | null): void {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (name) url.searchParams.set(QUERY_KEY, name);
  else url.searchParams.delete(QUERY_KEY);
  window.history.replaceState(window.history.state, "", `${url.pathname}${url.search}`);
}

function copyName(name: string, taken: Set<string>): string {
  const base = `${name.slice(0, 55)}-copy`;
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) if (!taken.has(`${base}-${n}`)) return `${base}-${n}`;
}

/** Workflows > Builder: the list of saved workflows, and the canvas that edits one. */
export function Builder({ active }: { active: boolean }) {
  const { t } = useI18n();
  const workflows = useAsync("workflows:definitions", listWorkflowDefinitions);
  const catalog = useAsync("workflows:steps", listWorkflowStepKinds);
  const runs = useAsync("workflows:builder:last-runs", () => listWorkflowRunsIfAvailable());
  const [editing, setEditing] = useState<Editing>(null);
  const [error, setError] = useState<string | null>(null);
  const [templates, setTemplates] = useState(false);
  const [deleting, setDeleting] = useState<WorkflowDefinition | null>(null);
  const [busy, setBusy] = useState(false);

  const start = useCallback((spec: WorkflowDefinitionInput, version: number | null) => {
    setEditing({ spec, version, key: Date.now() });
    writeQuery(version === null ? NEW : spec.name);
  }, []);

  const open = useCallback(
    async (name: string) => {
      setError(null);
      try {
        const def = await getWorkflowDefinition(name);
        start(
          {
            name: def.name,
            description: def.description ?? "",
            enabled: def.enabled,
            steps: def.steps,
            layout: def.layout ?? null,
          },
          def.version,
        );
      } catch (e) {
        writeQuery(null);
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [start],
  );

  // Reopen the workflow named in the URL (refresh, shared link).
  const [restored, setRestored] = useState(false);
  useEffect(() => {
    if (!active || restored) return;
    setRestored(true);
    const wanted = readQuery();
    if (wanted === NEW) start(toSpec(EMPTY_DOC), null);
    else if (wanted) void open(wanted);
  }, [active, restored, open, start]);

  const lastRun = useMemo(() => {
    const latest = new Map<string, BuilderRun>();
    for (const run of runs.data ?? []) {
      const seen = latest.get(run.workflow);
      if (!seen || run.created_at > seen.created_at) latest.set(run.workflow, run);
    }
    return latest;
  }, [runs.data]);

  async function duplicate(def: WorkflowDefinition) {
    setError(null);
    setBusy(true);
    try {
      const full = await getWorkflowDefinition(def.name);
      const name = copyName(def.name, new Set((workflows.data ?? []).map((w) => w.name)));
      await createWorkflowDefinition({
        name,
        description: full.description ?? "",
        enabled: false,
        steps: full.steps,
        layout: full.layout ?? null,
      });
      workflows.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function remove(def: WorkflowDefinition) {
    setBusy(true);
    try {
      await deleteWorkflowDefinition(def.name);
      workflows.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeleting(null);
      setBusy(false);
    }
  }

  if (catalog.data && editing) {
    return (
      <WorkflowCanvasEditor
        key={editing.key}
        initial={editing.spec}
        version={editing.version}
        catalog={catalog.data}
        active={active}
        assistantSlot={(editor) => (
          <AssistantPanel
            spec={editor.spec}
            catalog={editor.catalog}
            // A proposal carries the steps; the workflow's own settings stay.
            onApply={(next) => editor.apply({ ...editor.spec, ...next })}
            onPreview={(next) => editor.preview(next ? { ...editor.spec, ...next } : null)}
            className="h-full"
          />
        )}
        onSaved={(saved) => {
          writeQuery(saved.name);
          workflows.reload();
        }}
        onClose={() => {
          setEditing(null);
          writeQuery(null);
          workflows.reload();
          runs.reload();
        }}
      />
    );
  }

  const columns: Column<WorkflowDefinition>[] = [
    {
      key: "name",
      header: "Name",
      sortAccessor: (w) => w.name,
      render: (w) => (
        <div className="min-w-0">
          <p className="font-mono text-xs text-foreground">{w.name}</p>
          {w.description && (
            <p className="max-w-md truncate text-xs text-muted-foreground">{w.description}</p>
          )}
        </div>
      ),
    },
    {
      key: "steps",
      header: "Steps",
      sortAccessor: (w) => w.steps.length,
      render: (w) => (
        <span className="text-xs text-muted-foreground">
          <span className="tabular-nums text-foreground">{w.steps.length}</span>
          <span className="ml-2 font-mono">
            {[...new Set(w.steps.map((s) => s.kind))].slice(0, 4).join(", ")}
          </span>
        </span>
      ),
    },
    ...(runs.data
      ? [
          {
            key: "last_run",
            header: "Latest run",
            sortAccessor: (w: WorkflowDefinition) => lastRun.get(w.name)?.created_at ?? "",
            render: (w: WorkflowDefinition) => {
              const run = lastRun.get(w.name);
              if (!run) return <span className="text-xs text-muted-foreground">—</span>;
              return (
                <span className="inline-flex items-center gap-2 text-xs text-muted-foreground">
                  <Badge tone={RUN_STATUS_TONE[run.status]}>{RUN_STATUS_LABEL[run.status]}</Badge>
                  {new Date(run.created_at).toLocaleString()}
                </span>
              );
            },
          } satisfies Column<WorkflowDefinition>,
        ]
      : []),
    {
      key: "status",
      header: "Status",
      render: (w) => (w.enabled ? <Badge tone="ok">Enabled</Badge> : <Badge>Disabled</Badge>),
    },
    {
      key: "updated",
      header: "Updated",
      sortAccessor: (w) => w.updated_at,
      render: (w) => (
        <span className="text-xs text-muted-foreground">
          <span className="mr-2 font-mono tabular-nums">v{w.version}</span>
          {w.updated_at ? new Date(w.updated_at).toLocaleString() : "—"}
        </span>
      ),
    },
    {
      key: "actions",
      header: "",
      className: "w-px whitespace-nowrap",
      render: (w) => (
        <span className="flex justify-end gap-1" onClick={(e) => e.stopPropagation()}>
          <IconButton
            label="Duplicate"
            className="h-8 w-8"
            disabled={busy}
            onClick={() => void duplicate(w)}
          >
            <Copy className="h-3.5 w-3.5" />
          </IconButton>
          <IconButton label="Delete" className="h-8 w-8" onClick={() => setDeleting(w)}>
            <Trash2 className="h-3.5 w-3.5" />
          </IconButton>
        </span>
      ),
    },
  ];

  const rows = workflows.data;

  return (
    <div>
      <PageHeader
        title="Builder"
        subtitle="Compose document, security and model steps into a reusable workflow."
        actions={
          <>
            <Button variant="secondary" onClick={() => setTemplates(true)} disabled={!catalog.data}>
              <LayoutTemplate className="h-4 w-4" />
              Start from a template
            </Button>
            <Button onClick={() => start(toSpec(EMPTY_DOC), null)} disabled={!catalog.data}>
              <Plus className="h-4 w-4" />
              New workflow
            </Button>
          </>
        }
      />

      {catalog.error != null && (
        <Alert tone="warn" className="mb-4">
          {t("The step catalog could not be loaded; the editor is unavailable.")}
        </Alert>
      )}
      {error && <Alert className="mb-4">{error}</Alert>}

      {rows && rows.length > 0 && (
        <ResultLine
          shown={rows.length}
          total={rows.length}
          noun="workflows"
          onFetch={workflows.reload}
        />
      )}
      <Table
        columns={columns}
        rows={rows}
        getRowKey={(w) => w.name}
        loading={workflows.loading}
        error={workflows.error}
        emptyLabel="No workflows yet"
        emptyDescription="Create one on the canvas, or start from a template."
        emptyIcon={<Workflow className="h-5 w-5" />}
        onRowClick={(w) => void open(w.name)}
      />

      <TemplateDialog
        open={templates}
        onClose={() => setTemplates(false)}
        onPick={(template) => {
          setTemplates(false);
          start({ ...template, enabled: true }, null);
        }}
      />
      <Dialog
        open={deleting !== null}
        onClose={() => setDeleting(null)}
        title="Delete this workflow?"
        subtitle={deleting?.name}
        footer={
          <>
            <Button variant="ghost" onClick={() => setDeleting(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={busy}
              onClick={() => deleting && void remove(deleting)}
            >
              Delete
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted-foreground">
          {t("Its schedules and triggers will have nothing to start. Past runs are kept.")}
        </p>
      </Dialog>
    </div>
  );
}
