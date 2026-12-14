"use client";

import { useState } from "react";
import { FileStack, Plus, Workflow } from "lucide-react";
import {
  getWorkflowDefinition,
  listWorkflowDefinitions,
  listWorkflowStepKinds,
  type WorkflowDefinition,
  type WorkflowDefinitionInput,
} from "@/lib/api/workflows";
import { useAsync } from "@/lib/useAsync";
import { useI18n } from "@/lib/i18n";
import { PageHeader } from "../patterns/PageHeader";
import { ResultLine } from "../patterns/ResultLine";
import { Table, type Column } from "../patterns/Table";
import { Alert, Badge, Button, Card } from "../ui";
import { WorkflowEditor } from "./builder/WorkflowEditor";
import { EMPTY_WORKFLOW, STARTER_TEMPLATES } from "./builder/model";

type Editing = { spec: WorkflowDefinitionInput; isNew: boolean; key: number } | null;

function toInput(def: WorkflowDefinition): WorkflowDefinitionInput {
  return {
    name: def.name,
    description: def.description ?? "",
    enabled: def.enabled,
    steps: def.steps,
  };
}

/** Workflows > Builder: saved workflows, and an editor that composes steps from the catalog. */
export function Builder({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const workflows = useAsync("workflows:definitions", listWorkflowDefinitions);
  const catalog = useAsync("workflows:steps", listWorkflowStepKinds);
  const [editing, setEditing] = useState<Editing>(null);
  const [openError, setOpenError] = useState<string | null>(null);

  const start = (spec: WorkflowDefinitionInput, isNew: boolean) =>
    setEditing({ spec: JSON.parse(JSON.stringify(spec)) as WorkflowDefinitionInput, isNew, key: Date.now() });

  async function open(name: string) {
    setOpenError(null);
    try {
      start(toInput(await getWorkflowDefinition(name)), false);
    } catch (e) {
      setOpenError(e instanceof Error ? e.message : String(e));
    }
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
            <p className="truncate text-xs text-muted-foreground">{w.description}</p>
          )}
        </div>
      ),
    },
    {
      key: "steps",
      header: "Steps",
      render: (w) => (
        <span className="font-mono text-xs text-muted-foreground">
          {w.steps.map((s) => s.kind).join(" → ")}
        </span>
      ),
    },
    {
      key: "version",
      header: "Version",
      sortAccessor: (w) => w.version,
      render: (w) => <span className="tabular-nums">v{w.version}</span>,
    },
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
          {w.updated_at ? new Date(w.updated_at).toLocaleString() : "—"}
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
          <Button onClick={() => start(EMPTY_WORKFLOW, true)} disabled={!catalog.data}>
            <Plus className="h-4 w-4" />
            New workflow
          </Button>
        }
      />

      {catalog.error != null && (
        <Alert tone="warn" className="mb-4">
          {t("The step catalog could not be loaded; the editor is unavailable.")}
        </Alert>
      )}
      {openError && <Alert className="mb-4">{openError}</Alert>}

      {editing && catalog.data ? (
        <WorkflowEditor
          key={editing.key}
          initial={editing.spec}
          isNew={editing.isNew}
          catalog={catalog.data}
          onSaved={() => workflows.reload()}
          onDeleted={() => {
            setEditing(null);
            workflows.reload();
          }}
          onClose={() => setEditing(null)}
        />
      ) : (
        <div className="space-y-6">
          <div>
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
              emptyDescription="Start from a template below or create one from scratch."
              emptyIcon={<Workflow className="h-5 w-5" />}
              onRowClick={(w) => void open(w.name)}
            />
          </div>

          <div>
            <h2 className="mb-3 text-sm font-semibold text-foreground">
              {t("Start from a template")}
            </h2>
            <div className="grid gap-4 md:grid-cols-2">
              {STARTER_TEMPLATES.map((tpl) => (
                <Card
                  key={tpl.id}
                  title={tpl.title}
                  subtitle={tpl.summary}
                  icon={<FileStack className="h-4 w-4" />}
                  actions={
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={!catalog.data}
                      onClick={() => start(tpl.spec, true)}
                    >
                      Use template
                    </Button>
                  }
                >
                  <p className="font-mono text-xs text-muted-foreground">
                    {tpl.spec.steps.map((s) => s.kind).join(" → ")}
                  </p>
                </Card>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
