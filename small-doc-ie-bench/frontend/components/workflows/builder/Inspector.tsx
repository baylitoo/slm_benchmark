"use client";

import { Copy, ExternalLink, Play, Plus, Trash2, X } from "lucide-react";
import { useEffect, useState, type ComponentProps } from "react";
import type { StepKindInfo, StepParamInfo } from "@/lib/api/workflows";
import { useI18n } from "@/lib/i18n";
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Field,
  IconButton,
  Segmented,
  Select,
  TextArea,
  TextInput,
} from "../../ui";
import {
  INPUT_TYPES,
  START,
  badStepRefs,
  branchNames,
  branchesOf,
  collectStrings,
  describeWait,
  durationSeconds,
  formatDuration,
  isCondition,
  setBranch,
  setBranches,
  setDefaultBranch,
  setLabel,
  setParam,
  titleOf,
  topoOrder,
  updateStep,
  variableOptions,
  wouldCreateCycle,
  type BranchSpec,
  type BuilderDoc,
  type BuilderStep,
  type InputField,
  type InputType,
  type NodeRunState,
  type Problem,
  type VariableOption,
} from "./graph";
import {
  RUN_STATUS_LABEL,
  RUN_STATUS_TONE,
  StartIcon,
  TRIGGER_TONE,
  kindIcon,
  toneOf,
} from "./kinds";
import { ParamField, TemplateField, type PickerOptions } from "./ParamField";
import { IconTile } from "./StepCard";

export type InspectorTab = "settings" | "run";

/** How an edit is grouped for undo: edits with the same key made in a row are one step back. */
export type Commit = (next: BuilderDoc, coalesceKey?: string) => void;

function ProblemList({ problems }: { problems: Problem[] }) {
  const { t } = useI18n();
  if (problems.length === 0) return null;
  const errors = problems.filter((p) => p.level === "error");
  const warnings = problems.filter((p) => p.level === "warning");
  return (
    <div className="space-y-2">
      {errors.length > 0 && (
        <Alert tone="err">
          {errors.map((p) => t(p.message, p.vars)).join(" ")}
        </Alert>
      )}
      {warnings.length > 0 && (
        <Alert tone="warn">
          {warnings.map((p) => t(p.message, p.vars)).join(" ")}
        </Alert>
      )}
    </div>
  );
}

function JsonBlock({ value }: { value: unknown }) {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return (
    <pre className="scroll-thin max-h-96 overflow-auto rounded border border-border bg-muted p-2 font-mono text-[11px] leading-4 text-foreground">
      {text}
    </pre>
  );
}

function RunTab({
  state,
  hasRun,
  onTest,
  testBusy,
  testNote,
}: {
  state: NodeRunState | undefined;
  hasRun: boolean;
  onTest?: () => void;
  testBusy?: boolean;
  testNote?: string | null;
}) {
  const { t } = useI18n();
  return (
    <div className="space-y-3">
      {onTest && (
        <div>
          <Button size="sm" variant="secondary" onClick={onTest} loading={testBusy}>
            <Play className="h-3.5 w-3.5" />
            Test this step
          </Button>
          <p className="mt-1 text-xs text-muted-foreground">
            {t("Runs this step alone, reading the outputs of the run shown on the canvas.")}
          </p>
          {testNote && (
            <Alert tone="warn" className="mt-2">
              {testNote}
            </Alert>
          )}
        </div>
      )}
      {!state ? (
        <p className="text-xs text-muted-foreground">
          {hasRun
            ? t("This step is not part of the run shown on the canvas.")
            : t("No run yet. Use Test or Run to see this step's output here.")}
        </p>
      ) : (
        <>
          <div className="flex items-center gap-2">
            <Badge tone={RUN_STATUS_TONE[state.status]}>{RUN_STATUS_LABEL[state.status]}</Badge>
            {state.durationMs !== null && (
              <span className="font-mono text-xs tabular-nums text-muted-foreground">
                {formatDuration(state.durationMs)}
              </span>
            )}
          </div>
          {state.reason && <p className="text-xs text-muted-foreground">{t(state.reason)}</p>}
          {state.error && (
            <div>
              <p className="mb-1 text-xs font-medium text-foreground">{t("Error")}</p>
              <Alert tone="err">{state.error}</Alert>
            </div>
          )}
          {state.output !== undefined && state.output !== null && (
            <div>
              <p className="mb-1 text-xs font-medium text-foreground">{t("Output")}</p>
              <JsonBlock value={state.output} />
            </div>
          )}
        </>
      )}
    </div>
  );
}

/**
 * A name that other things follow (a branch's steps): typed freely, applied
 * once, on blur or Enter, so a half-typed name never matches another one.
 */
function NameInput({
  value,
  onCommit,
  ...rest
}: { value: string; onCommit: (next: string) => void } & Omit<
  ComponentProps<typeof TextInput>,
  "value" | "onChange"
>) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const commit = () => {
    if (draft.trim() !== value) onCommit(draft.trim());
  };
  return (
    <TextInput
      {...rest}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
        if (e.key === "Escape") setDraft(value);
      }}
    />
  );
}

/**
 * A condition step's branches: a name and an expression each, tried in order.
 * Renaming a branch keeps the steps that sit on it.
 */
function BranchesField({
  doc,
  step,
  param,
  commit,
  variables,
  focusKey,
}: {
  doc: BuilderDoc;
  step: BuilderStep;
  param: StepParamInfo;
  commit: Commit;
  variables: VariableOption[];
  focusKey?: string | number | null;
}) {
  const { t } = useI18n();
  const branches = branchesOf(step);
  const set = (next: BranchSpec[], renamed?: Record<string, string>) =>
    commit(setBranches(doc, step.id, next, renamed), `branches:${step.id}`);
  const replace = (index: number, patch: Partial<BranchSpec>) =>
    branches.map((b, i) => (i === index ? { ...b, ...patch } : b));
  return (
    <fieldset>
      <legend className="mb-1.5 text-xs font-medium text-foreground">{t("Branches")}</legend>
      {param.help && <p className="mb-2 text-xs text-muted-foreground">{t(param.help)}</p>}
      <div className="space-y-2">
        {branches.map((branch, index) => {
          const shared = branches.filter((b) => b.name === branch.name).length > 1;
          return (
            <div
              key={index}
              data-testid={`branch-editor-${index}`}
              className="space-y-2 rounded border border-border p-2"
            >
              <div className="flex items-center gap-2">
                <NameInput
                  value={branch.name}
                  aria-label={t("Branch name")}
                  placeholder="Pro"
                  onCommit={(name) =>
                    set(
                      replace(index, { name }),
                      shared || !name ? undefined : { [branch.name.trim()]: name },
                    )
                  }
                  className="h-8 min-w-0 flex-1 text-xs"
                />
                <IconButton
                  label="Remove branch"
                  className="h-8 w-8"
                  disabled={branches.length === 1}
                  onClick={() => set(branches.filter((_, i) => i !== index))}
                >
                  <X className="h-3.5 w-3.5" />
                </IconButton>
              </div>
              <TemplateField
                label="When"
                value={branch.when}
                placeholder="{{input.plan}} == pro"
                onChange={(when) => set(replace(index, { when }))}
                variables={variables}
                issues={badStepRefs(doc, step.id, branch.when)}
                focusKey={index === 0 ? focusKey : null}
              />
            </div>
          );
        })}
      </div>
      <Button
        size="sm"
        variant="secondary"
        className="mt-2"
        onClick={() => {
          const taken = new Set(branchNames(step));
          let name = "branch";
          for (let n = 2; taken.has(name); n++) name = `branch_${n}`;
          set([...branches, { name, when: "" }]);
        }}
      >
        <Plus className="h-3.5 w-3.5" />
        Add branch
      </Button>
    </fieldset>
  );
}

/** Which branch of each condition it waits for a step sits on. */
function BranchMembership({
  doc,
  step,
  commit,
}: {
  doc: BuilderDoc;
  step: BuilderStep;
  commit: Commit;
}) {
  const { t } = useI18n();
  const conditions = doc.steps.filter((s) => step.needs.includes(s.id) && isCondition(s));
  if (conditions.length === 0) return null;
  return (
    <div className="space-y-2 border-t border-border pt-3">
      {conditions.map((condition) => {
        const current = step.branch?.of === condition.id ? step.branch.name : "";
        const names = branchNames(condition);
        return (
          <Field
            key={condition.id}
            label={t("Branch of {step}", { step: titleOf(doc, condition.id) })}
            hint="The step runs only when the condition takes this branch."
            htmlFor={`branch-of-${condition.id}`}
          >
            <Select
              id={`branch-of-${condition.id}`}
              value={current}
              onChange={(e) =>
                commit(
                  setBranch(
                    doc,
                    step.id,
                    e.target.value ? { of: condition.id, name: e.target.value } : null,
                  ),
                )
              }
              className="h-9 text-xs"
            >
              <option value="">{t("Any branch")}</option>
              {[...new Set([...names, ...(current ? [current] : [])])].map((name) => (
                <option key={name} value={name}>
                  {names.includes(name) ? name : t("{branch} (removed)", { branch: name })}
                </option>
              ))}
            </Select>
          </Field>
        );
      })}
    </div>
  );
}

function StartSettings({ doc, commit }: { doc: BuilderDoc; commit: Commit }) {
  const { t } = useI18n();
  const setField = (index: number, patch: Partial<InputField>, key: string) =>
    commit(
      { ...doc, inputs: doc.inputs.map((f, i) => (i === index ? { ...f, ...patch } : f)) },
      `input:${index}:${key}`,
    );
  return (
    <div className="space-y-3">
      <Field label="Name" hint="Shown on the trigger node." htmlFor="wf-trigger-name">
        <TextInput
          id="wf-trigger-name"
          value={doc.labels?.[START] ?? ""}
          placeholder="Form submitted"
          onChange={(e) => commit(setLabel(doc, START, e.target.value), "label:start")}
          className="h-8 text-xs"
        />
      </Field>
      <p className="text-xs text-muted-foreground">
        {t(
          "These fields are what a run receives. Steps read them as {{input.name}}; they also build the form shown when you run the workflow.",
        )}
      </p>
      {doc.inputs.map((field, index) => (
        <div key={index} className="space-y-2 rounded border border-border p-2">
          <div className="flex items-center gap-2">
            <TextInput
              value={field.name}
              aria-label={t("Input name")}
              placeholder="name"
              onChange={(e) => setField(index, { name: e.target.value }, "name")}
              className="h-8 min-w-0 flex-1 font-mono text-xs"
            />
            <Select
              value={field.type}
              aria-label={t("Input type")}
              onChange={(e) => setField(index, { type: e.target.value as InputType }, "type")}
              className="h-8 w-24 text-xs"
            >
              {INPUT_TYPES.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </Select>
            <IconButton
              label="Remove input"
              className="h-8 w-8"
              onClick={() => commit({ ...doc, inputs: doc.inputs.filter((_, i) => i !== index) })}
            >
              <X className="h-3.5 w-3.5" />
            </IconButton>
          </div>
          <TextInput
            value={field.description ?? ""}
            aria-label={t("Input description")}
            placeholder="Description (shown in the run form)"
            onChange={(e) =>
              setField(index, { description: e.target.value || undefined }, "description")
            }
            className="h-8 text-xs"
          />
          <TextInput
            value={field.example ?? ""}
            aria-label={t("Input example")}
            placeholder="Example value (shown on the trigger node)"
            onChange={(e) => setField(index, { example: e.target.value || undefined }, "example")}
            className="h-8 font-mono text-xs"
          />
          <Checkbox
            label="Required"
            checked={field.required === true}
            onChange={(e) => setField(index, { required: e.target.checked || undefined }, "req")}
          />
        </div>
      ))}
      <Button
        size="sm"
        variant="secondary"
        onClick={() => {
          const taken = new Set(doc.inputs.map((f) => f.name));
          let name = "field";
          for (let n = 2; taken.has(name); n++) name = `field_${n}`;
          commit({ ...doc, inputs: [...doc.inputs, { name, type: "text" }] });
        }}
      >
        <Plus className="h-3.5 w-3.5" />
        Add input
      </Button>
    </div>
  );
}

function WorkflowSettings({ doc, commit }: { doc: BuilderDoc; commit: Commit }) {
  const { t } = useI18n();
  return (
    <div className="space-y-4">
      <Field label="Description" htmlFor="wf-description">
        <TextArea
          id="wf-description"
          rows={3}
          value={doc.description}
          onChange={(e) => commit({ ...doc, description: e.target.value }, "description")}
          className="text-xs"
        />
      </Field>
      <Checkbox
        label="Enabled"
        hint="Disabled workflows keep their definition but are not scheduled."
        checked={doc.enabled}
        onChange={(e) => commit({ ...doc, enabled: e.target.checked })}
      />
      <p className="text-xs leading-5 text-muted-foreground">
        {t(
          "Select a step to edit it. Use the + on a step to add the next one, drag a step from the left, or drop one on a link to insert it.",
        )}
      </p>
    </div>
  );
}

/** Right panel: the selected step's settings and run result, the Start inputs, or the workflow itself. */
export function Inspector({
  doc,
  catalog,
  selectedId,
  problems,
  pickers,
  tab,
  onTab,
  runState,
  hasRun,
  focus,
  commit,
  onDelete,
  onDuplicate,
  onTestStep,
  testBusy,
  testNote,
}: {
  doc: BuilderDoc;
  catalog: StepKindInfo[];
  /** A step id, START, or null for the workflow itself. */
  selectedId: string | null;
  problems: Problem[];
  pickers: PickerOptions;
  tab: InspectorTab;
  onTab: (tab: InspectorTab) => void;
  runState?: NodeRunState;
  hasRun: boolean;
  /** Field to focus, with a counter so the same field can be focused again. */
  focus?: { field: string; tick: number } | null;
  commit: Commit;
  onDelete: (id: string) => void;
  onDuplicate: (id: string) => void;
  onTestStep?: (id: string) => void;
  testBusy?: boolean;
  testNote?: string | null;
}) {
  const { t } = useI18n();
  const step = doc.steps.find((s) => s.id === selectedId);
  const own = problems.filter((p) => p.nodeId === selectedId);

  if (selectedId === START) {
    return (
      <div className="space-y-4 p-3">
        <div className="flex items-center gap-2">
          <IconTile icon={StartIcon} tone={TRIGGER_TONE} />
          <h2 className="text-sm font-semibold text-foreground">{t("Workflow input")}</h2>
        </div>
        <ProblemList problems={own} />
        <StartSettings doc={doc} commit={commit} />
      </div>
    );
  }

  if (!step) {
    return (
      <div className="space-y-4 p-3">
        <h2 className="text-sm font-semibold text-foreground">{t("Workflow")}</h2>
        <ProblemList problems={problems.filter((p) => !p.nodeId)} />
        <WorkflowSettings doc={doc} commit={commit} />
      </div>
    );
  }

  const info = catalog.find((c) => c.kind === step.kind);
  const Icon = kindIcon(step.kind);
  const variables = variableOptions(doc, step.id, catalog);
  const focusKey = (field: string) => (focus?.field === field ? focus.tick : null);
  const others = topoOrder(doc.steps).order.filter((id) => id !== step.id);
  const blockedOrder = topoOrder(doc.steps).cyclic.filter((id) => id !== step.id);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="space-y-2 border-b border-border p-3">
        <div className="flex items-center gap-2">
          <IconTile icon={Icon} tone={toneOf(info)} />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-semibold text-foreground">
              {titleOf(doc, step.id)}
            </p>
            <p className="truncate text-xs text-muted-foreground">
              {t(info?.label ?? step.kind)} · <span className="font-mono">{step.id}</span>
            </p>
          </div>
          <IconButton label="Duplicate step" className="h-8 w-8" onClick={() => onDuplicate(step.id)}>
            <Copy className="h-3.5 w-3.5" />
          </IconButton>
          <IconButton label="Delete step" className="h-8 w-8" onClick={() => onDelete(step.id)}>
            <Trash2 className="h-3.5 w-3.5" />
          </IconButton>
        </div>
        {info?.writes_external && (
          <Badge tone="warn">
            <ExternalLink className="h-3 w-3" />
            Writes outside the platform
          </Badge>
        )}
        <Segmented<InspectorTab>
          value={tab}
          onChange={onTab}
          options={[
            { value: "settings", label: "Settings" },
            { value: "run", label: "Run" },
          ]}
        />
      </div>
      <div className="scroll-thin min-h-0 flex-1 space-y-4 overflow-y-auto p-3">
        {tab === "run" ? (
          <RunTab
            state={runState}
            hasRun={hasRun}
            onTest={onTestStep ? () => onTestStep(step.id) : undefined}
            testBusy={testBusy}
            testNote={testNote}
          />
        ) : (
          <>
            <ProblemList problems={own} />
            {info?.description && (
              <p className="text-xs leading-5 text-muted-foreground">{t(info.description)}</p>
            )}
            {(info?.params ?? []).map((param) =>
              param.type === "branches" ? (
                <BranchesField
                  key={param.name}
                  doc={doc}
                  step={step}
                  param={param}
                  commit={commit}
                  variables={variables}
                  focusKey={focusKey(param.name)}
                />
              ) : isCondition(step) && param.name === "default" ? (
                <Field
                  key={param.name}
                  label={t("Default branch")}
                  hint={param.help || undefined}
                  htmlFor="wf-default-branch"
                >
                  <NameInput
                    id="wf-default-branch"
                    value={typeof step.params.default === "string" ? step.params.default : ""}
                    placeholder="else"
                    onCommit={(name) => commit(setDefaultBranch(doc, step.id, name))}
                    className="h-9 text-xs"
                  />
                </Field>
              ) : (
              <ParamField
                key={param.name}
                param={param}
                value={step.params[param.name]}
                onChange={(value) =>
                  commit(setParam(doc, step.id, param.name, value), `param:${step.id}:${param.name}`)
                }
                variables={variables}
                issues={collectStrings(step.params[param.name]).flatMap((text) =>
                  badStepRefs(doc, step.id, text),
                )}
                pickers={pickers}
                missing={own.some(
                  (p) =>
                    (p.code === "missing_param" || p.code === "duration") &&
                    p.field === param.name,
                )}
                focusKey={focusKey(param.name)}
              />
              ),
            )}
            {step.kind === "delay" &&
              typeof step.params.duration === "string" &&
              durationSeconds(step.params.duration) !== null && (
                <p className="-mt-2 text-xs text-muted-foreground">
                  {t("Waits {duration}.", {
                    duration: describeWait(durationSeconds(step.params.duration)!),
                  })}
                </p>
              )}

            <fieldset className="border-t border-border pt-3">
              <legend className="float-left mb-1.5 text-xs font-medium text-foreground">
                {t("Runs after")}
              </legend>
              <div className="clear-both space-y-1">
                {others.length + blockedOrder.length === 0 && (
                  <p className="text-xs text-muted-foreground">
                    {t("This is the only step: it runs first.")}
                  </p>
                )}
                {[...others, ...blockedOrder].map((id) => {
                  const checked = step.needs.includes(id);
                  const loop = !checked && wouldCreateCycle(doc.steps, id, step.id);
                  return (
                    <Checkbox
                      key={id}
                      label={<span className="font-mono">{id}</span>}
                      hint={loop ? "Would create a loop: it already waits for this step." : undefined}
                      checked={checked}
                      disabled={loop}
                      className={loop ? "cursor-not-allowed opacity-60" : undefined}
                      onChange={(e) =>
                        commit(
                          updateStep(doc, step.id, {
                            needs: e.target.checked
                              ? [...step.needs, id]
                              : step.needs.filter((n) => n !== id),
                          }),
                        )
                      }
                    />
                  );
                })}
                {step.needs.length === 0 && others.length > 0 && (
                  <p className="text-xs text-muted-foreground">
                    {t("Nothing selected: this step runs first, right after Start.")}
                  </p>
                )}
                {step.needs.length > 1 && (
                  <p className="text-xs text-muted-foreground">
                    {t("Merge: this step waits for all of the selected steps.")}
                  </p>
                )}
              </div>
            </fieldset>

            <BranchMembership doc={doc} step={step} commit={commit} />

            <div className="border-t border-border pt-3">
              <TemplateField
                label="Only if…"
                hint="Leave empty to always run. The step is skipped unless this is true, e.g. {{steps.check.output.verdict}} == allow."
                value={step.when}
                onChange={(when) => commit(updateStep(doc, step.id, { when }), `when:${step.id}`)}
                variables={variables}
                issues={badStepRefs(doc, step.id, step.when)}
                invalid={own.some((p) => p.code === "condition")}
                focusKey={focusKey("when")}
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
