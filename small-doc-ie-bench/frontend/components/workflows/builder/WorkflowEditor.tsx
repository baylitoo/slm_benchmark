"use client";

import { useState } from "react";
import { CheckCircle2, Play, Plus, Save, Trash2 } from "lucide-react";
import { ApiUnavailable } from "@/lib/api/core";
import {
  createWorkflowDefinition,
  deleteWorkflowDefinition,
  startWorkflowDefinitionRun,
  updateWorkflowDefinition,
  validateWorkflowDefinition,
  type StepKindInfo,
  type WorkflowDefinitionInput,
  type WorkflowStepKind,
  type WorkflowValidationIssue,
} from "@/lib/api/workflows";
import { useI18n } from "@/lib/i18n";
import {
  Alert,
  Button,
  Card,
  Checkbox,
  EmptyState,
  Field,
  Segmented,
  Select,
  TextArea,
  TextInput,
} from "../../ui";
import { StepCard } from "./StepCard";
import { EMPTY_WORKFLOW, cleanSpec, moveStep, newStep } from "./model";

type View = "form" | "json";
type Notice = { tone: "err" | "warn" | "info"; text: string } | null;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** Index of the first step the form cannot render, or -1. */
function badStepIndex(steps: unknown[]): number {
  return steps.findIndex(
    (s) =>
      !isRecord(s) ||
      typeof s.kind !== "string" ||
      typeof s.id !== "string" ||
      (s.params !== undefined && !isRecord(s.params)),
  );
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function WorkflowEditor({
  initial,
  isNew,
  catalog,
  onSaved,
  onDeleted,
  onClose,
}: {
  initial: WorkflowDefinitionInput;
  isNew: boolean;
  catalog: StepKindInfo[];
  onSaved: (name: string) => void;
  onDeleted: () => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [spec, setSpec] = useState<WorkflowDefinitionInput>(initial);
  const [saved, setSaved] = useState(!isNew);
  const [view, setView] = useState<View>("form");
  const [json, setJson] = useState("");
  const [addKind, setAddKind] = useState<WorkflowStepKind>(catalog[0]?.kind ?? "parse");
  const [issues, setIssues] = useState<WorkflowValidationIssue[]>([]);
  const [notice, setNotice] = useState<Notice>(null);
  const [busy, setBusy] = useState<"validate" | "save" | "run" | "delete" | null>(null);

  const update = (next: WorkflowDefinitionInput) => {
    setSpec(next);
    setIssues([]);
    setNotice(null);
  };

  const switchView = (next: View) => {
    if (next === view) return;
    if (next === "json") setJson(JSON.stringify(cleanSpec(spec), null, 2));
    else if (!applyJson()) return;
    setView(next);
  };

  const applyJson = (): WorkflowDefinitionInput | null => {
    try {
      const parsed = JSON.parse(json) as WorkflowDefinitionInput;
      const steps: unknown[] = Array.isArray(parsed.steps) ? parsed.steps : [];
      const bad = badStepIndex(steps);
      if (bad >= 0) {
        setNotice({
          tone: "err",
          text: t("Step {n} needs a string id, a string kind and an object of params.", { n: bad + 1 }),
        });
        return null;
      }
      const next = {
        ...EMPTY_WORKFLOW,
        ...parsed,
        name: saved ? spec.name : (parsed.name ?? ""),
        steps: parsed.steps.map((s) => ({ ...s, params: s.params ?? {} })),
      };
      update(next);
      return next;
    } catch (e) {
      setNotice({ tone: "err", text: `${t("Invalid JSON")}: ${errorText(e)}` });
      return null;
    }
  };

  const current = (): WorkflowDefinitionInput | null =>
    view === "json" ? applyJson() : spec;

  async function validate(): Promise<boolean> {
    const next = current();
    if (!next) return false;
    setBusy("validate");
    try {
      const report = await validateWorkflowDefinition(cleanSpec(next));
      setIssues(report.errors);
      setNotice(report.valid ? { tone: "info", text: t("Workflow is valid.") } : null);
      return report.valid;
    } catch (e) {
      setNotice({ tone: "err", text: errorText(e) });
      return false;
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    const next = current();
    if (!next || !(await validate())) return;
    setBusy("save");
    try {
      const body = cleanSpec(next);
      const result = saved
        ? await updateWorkflowDefinition(body)
        : await createWorkflowDefinition(body);
      setSpec((prev) => ({ ...prev, name: body.name }));
      setSaved(true);
      setNotice({ tone: "info", text: t("Saved version {version}.", { version: result.version }) });
      onSaved(result.name);
    } catch (e) {
      setNotice({ tone: "err", text: errorText(e) });
    } finally {
      setBusy(null);
    }
  }

  async function run() {
    setBusy("run");
    try {
      const result = await startWorkflowDefinitionRun(spec.name);
      const id = result.id ?? result.run_id;
      setNotice({
        tone: "info",
        text: id ? t("Run {id} queued.", { id }) : t("Run queued."),
      });
    } catch (e) {
      setNotice(
        e instanceof ApiUnavailable
          ? { tone: "warn", text: t("The workflow executor is not available yet on this server.") }
          : { tone: "err", text: errorText(e) },
      );
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    if (!window.confirm(t("Delete workflow {name}?", { name: spec.name }))) return;
    setBusy("delete");
    try {
      await deleteWorkflowDefinition(spec.name);
      onDeleted();
    } catch (e) {
      setNotice({ tone: "err", text: errorText(e) });
      setBusy(null);
    }
  }

  const steps = spec.steps;
  const setSteps = (next: typeof steps) => update({ ...spec, steps: next });

  return (
    <Card
      title={isNew && !saved ? "New workflow" : spec.name}
      subtitle="Steps run in order; each step can read the output of any step before it."
      actions={
        <Segmented<View>
          value={view}
          onChange={switchView}
          options={[
            { value: "form", label: "Form" },
            { value: "json", label: "JSON" },
          ]}
        />
      }
    >
      <div className="space-y-5">
        {view === "json" ? (
          <TextArea
            aria-label="Workflow JSON"
            rows={18}
            className="font-mono text-xs"
            value={json}
            onChange={(e) => setJson(e.target.value)}
          />
        ) : (
          <>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Name" htmlFor="wf-name" required hint="Lowercase letters, digits and dashes.">
                <TextInput
                  id="wf-name"
                  value={spec.name}
                  disabled={saved}
                  placeholder="invoice-intake"
                  onChange={(e) => update({ ...spec, name: e.target.value })}
                />
              </Field>
              <Field label="Description" htmlFor="wf-description">
                <TextInput
                  id="wf-description"
                  value={spec.description}
                  onChange={(e) => update({ ...spec, description: e.target.value })}
                />
              </Field>
              <Checkbox
                label="Enabled"
                hint="Disabled workflows keep their definition but are not scheduled."
                checked={spec.enabled}
                onChange={(e) => update({ ...spec, enabled: e.target.checked })}
              />
            </div>

            {steps.length === 0 ? (
              <EmptyState
                title="No steps yet"
                description="Add a step from the catalog below to start the pipeline."
              />
            ) : (
              <ol className="space-y-3">
                {steps.map((step, i) => (
                  <StepCard
                    key={i}
                    step={step}
                    index={i}
                    count={steps.length}
                    info={catalog.find((c) => c.kind === step.kind)}
                    earlierIds={steps.slice(0, i).map((s) => s.id)}
                    onChange={(s) => setSteps(steps.map((old, j) => (j === i ? s : old)))}
                    onMove={(delta) => setSteps(moveStep(steps, i, delta))}
                    onRemove={() => setSteps(steps.filter((_, j) => j !== i))}
                  />
                ))}
              </ol>
            )}

            <div className="flex flex-wrap items-end gap-2">
              <Field label="Add a step" htmlFor="wf-add-kind" className="w-64">
                <Select
                  id="wf-add-kind"
                  value={addKind}
                  onChange={(e) => setAddKind(e.target.value as WorkflowStepKind)}
                >
                  {catalog.map((c) => (
                    <option key={c.kind} value={c.kind}>
                      {c.label}
                    </option>
                  ))}
                </Select>
              </Field>
              <Button
                variant="secondary"
                onClick={() => setSteps([...steps, newStep(addKind, steps, catalog)])}
                disabled={catalog.length === 0}
              >
                <Plus className="h-4 w-4" />
                Add step
              </Button>
            </div>
          </>
        )}

        {issues.length > 0 && (
          <Alert tone="err">
            <span className="block font-medium">{t("Fix these before saving:")}</span>
            <ul className="mt-1 list-disc pl-4">
              {issues.map((issue, i) => (
                <li key={i}>
                  <span className="font-mono text-xs">{issue.path}</span> {issue.message}
                </li>
              ))}
            </ul>
          </Alert>
        )}
        {notice && <Alert tone={notice.tone}>{notice.text}</Alert>}

        <div className="flex flex-wrap items-center gap-2 border-t border-border pt-4">
          <Button onClick={save} loading={busy === "save"} disabled={busy !== null}>
            <Save className="h-4 w-4" />
            Save
          </Button>
          <Button
            variant="secondary"
            onClick={validate}
            loading={busy === "validate"}
            disabled={busy !== null}
          >
            <CheckCircle2 className="h-4 w-4" />
            Validate
          </Button>
          <Button
            variant="secondary"
            onClick={run}
            loading={busy === "run"}
            disabled={busy !== null || !saved}
            title={saved ? undefined : "Save the workflow before running it."}
          >
            <Play className="h-4 w-4" />
            Run
          </Button>
          <Button variant="ghost" onClick={onClose} disabled={busy !== null}>
            Close
          </Button>
          {saved && (
            <Button
              variant="ghost"
              className="ml-auto text-rose-600 dark:text-rose-400"
              onClick={remove}
              loading={busy === "delete"}
              disabled={busy !== null}
            >
              <Trash2 className="h-4 w-4" />
              Delete
            </Button>
          )}
        </div>
      </div>
    </Card>
  );
}
