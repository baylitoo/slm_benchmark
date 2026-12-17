// Workflow definitions (GET/POST/PUT/DELETE /v1/workflows, /steps, /validate)
// and the read-only calls the Builder makes into its sibling surfaces (runs,
// schedules, triggers, templates, connectors). Those surfaces ship separately:
// every `*IfAvailable` call resolves to null while its route is not mounted.

import { ApiUnavailable, request } from "./core";

export type WorkflowStepKind =
  | "parse"
  | "chunk"
  | "embed"
  | "extract"
  | "pii_detect"
  | "anonymize"
  | "guardrails"
  | "transcribe"
  | "chat"
  | "agent"
  | "http"
  | "deliver"
  | "condition"
  | "delay";

export interface WorkflowStep {
  id: string;
  kind: WorkflowStepKind;
  params: Record<string, unknown>;
  /** Steps that must finish first. Absent/null = after the previous listed step; [] = a root. */
  needs?: string[] | null;
  /** The step runs only if this template renders truthy. */
  when?: string | null;
}

export interface WorkflowDefinitionInput {
  name: string;
  description: string;
  steps: WorkflowStep[];
  enabled: boolean;
  /** Canvas state owned by the Builder (see builder/graph.ts `BuilderLayout`). */
  layout?: Record<string, unknown> | null;
}

export interface WorkflowDefinition extends WorkflowDefinitionInput {
  version: number;
  created_at: string | null;
  updated_at: string | null;
}

export type StepParamType =
  | "string"
  | "text"
  | "template"
  | "integer"
  | "boolean"
  | "select"
  | "string_list"
  | "branches"
  | "duration";

export interface StepParamInfo {
  name: string;
  type: StepParamType;
  required: boolean;
  default: unknown;
  help: string;
  options: string[];
  picker?: "model" | "speech_model" | "schema" | "agent" | "connector" | null;
}

export interface StepOutputInfo {
  path: string;
  type: "string" | "number" | "boolean" | "object" | "array";
  description: string;
}

export type StepGroup = "documents" | "security" | "models" | "output" | "logic";
/** Hue of a step's icon tile on the canvas. */
export type StepTone = "orange" | "violet" | "blue" | "teal" | "rose" | "amber";

export interface StepKindInfo {
  kind: WorkflowStepKind;
  label: string;
  category: "documents" | "security" | "inference" | "integration" | "logic";
  description: string;
  params: StepParamInfo[];
  group?: StepGroup;
  tone?: StepTone | null;
  outputs?: StepOutputInfo[];
  writes_external?: boolean;
}

export interface WorkflowValidationIssue {
  path: string;
  message: string;
}

export interface WorkflowValidationReport {
  valid: boolean;
  errors: WorkflowValidationIssue[];
}

const BASE = "/v1/workflows";
const path = (name: string) => `${BASE}/${encodeURIComponent(name)}`;

export function listWorkflowDefinitions(): Promise<WorkflowDefinition[]> {
  return request<WorkflowDefinition[]>(BASE);
}

export function getWorkflowDefinition(name: string): Promise<WorkflowDefinition> {
  return request<WorkflowDefinition>(path(name));
}

export function createWorkflowDefinition(
  spec: WorkflowDefinitionInput,
): Promise<WorkflowDefinition> {
  return request<WorkflowDefinition>(BASE, { method: "POST", body: JSON.stringify(spec) });
}

export function updateWorkflowDefinition(
  spec: WorkflowDefinitionInput,
): Promise<WorkflowDefinition> {
  return request<WorkflowDefinition>(path(spec.name), {
    method: "PUT",
    body: JSON.stringify(spec),
  });
}

export function deleteWorkflowDefinition(name: string): Promise<{ deleted: string }> {
  return request(path(name), { method: "DELETE" });
}

export function validateWorkflowDefinition(spec: unknown): Promise<WorkflowValidationReport> {
  return request<WorkflowValidationReport>(`${BASE}/validate`, {
    method: "POST",
    body: JSON.stringify(spec),
  });
}

export function listWorkflowStepKinds(): Promise<StepKindInfo[]> {
  return request<StepKindInfo[]>(`${BASE}/steps`);
}

// ---------------------------------------------------------------------------
// Runs (executor surface)
// ---------------------------------------------------------------------------

/** "skipped" is not sent by today's executor; the Builder also derives it for steps a finished run never reached. */
export type BuilderRunStatus =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "skipped";

export interface BuilderStepResult {
  id: string;
  status: BuilderRunStatus;
  output?: unknown;
  error?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface BuilderRun {
  id: string;
  workflow: string;
  status: BuilderRunStatus;
  trigger: string;
  input: Record<string, unknown>;
  steps: BuilderStepResult[];
  created_at: string;
  finished_at?: string | null;
}

export interface StartRunBody {
  input?: Record<string, unknown>;
  /** A WorkflowSpec to run without saving it; wins over the saved definition. */
  spec?: Record<string, unknown>;
  /** Asks the executor to simulate steps that write outside the platform. */
  dry_run?: boolean;
}

export function startWorkflowRun(
  name: string,
  body: StartRunBody = {},
): Promise<{ run_id: string; status: BuilderRunStatus; mode?: string }> {
  return request(`${path(name)}/runs`, {
    method: "POST",
    body: JSON.stringify({ input: body.input ?? {}, trigger: "manual", ...body }),
  });
}

export function getWorkflowRun(id: string): Promise<BuilderRun> {
  return request<BuilderRun>(`${BASE}/runs/${encodeURIComponent(id)}`);
}

async function ifAvailable<T>(call: Promise<T>): Promise<T | null> {
  try {
    return await call;
  } catch (e) {
    if (e instanceof ApiUnavailable) return null;
    throw e;
  }
}

/** Recent runs, newest first; null while the runs API is not mounted. */
export function listWorkflowRunsIfAvailable(
  workflow?: string,
  options: { includeDryRuns?: boolean } = {},
): Promise<BuilderRun[] | null> {
  const params = new URLSearchParams();
  if (workflow) params.set("workflow", workflow);
  if (options.includeDryRuns) params.set("include_dry_runs", "true");
  const qs = params.toString();
  return ifAvailable(request<BuilderRun[]>(`${BASE}/runs${qs ? `?${qs}` : ""}`));
}

// ---------------------------------------------------------------------------
// What starts a workflow (schedules, triggers), templates, connectors
// ---------------------------------------------------------------------------

export interface BuilderSchedule {
  id: string;
  name: string;
  workflow: string;
  cron: string;
  description?: string;
  enabled: boolean;
  next_fire_at?: string | null;
}

export interface BuilderTrigger {
  id: string;
  name: string;
  workflow: string;
  kind: "webhook" | "s3_watch" | "folder_watch" | "email_imap" | string;
  enabled: boolean;
  last_fired_at?: string | null;
}

export function listSchedulesIfAvailable(): Promise<BuilderSchedule[] | null> {
  return ifAvailable(request<BuilderSchedule[]>(`${BASE}/schedules`));
}

export function listTriggersIfAvailable(): Promise<BuilderTrigger[] | null> {
  return ifAvailable(
    request<{ triggers?: BuilderTrigger[] }>(`${BASE}/triggers`).then((r) => r.triggers ?? []),
  );
}

export interface BuilderTemplateSummary {
  id: string;
  title: string;
  industry?: string;
  summary: string;
  step_kinds: string[];
}

export interface BuilderTemplate extends BuilderTemplateSummary {
  description?: string;
  inputs?: { name: string; description?: string; example?: string }[];
  workflow: { name: string; description: string; steps: WorkflowStep[] };
}

export function listTemplatesIfAvailable(): Promise<BuilderTemplateSummary[] | null> {
  return ifAvailable(request<BuilderTemplateSummary[]>(`${BASE}/templates`));
}

export function getWorkflowTemplate(id: string): Promise<BuilderTemplate> {
  return request<BuilderTemplate>(`${BASE}/templates/${encodeURIComponent(id)}`);
}

export function listConnectorNamesIfAvailable(): Promise<string[] | null> {
  return ifAvailable(
    request<{ connectors?: { name: string }[] }>(`${BASE}/connectors`).then((r) =>
      (r.connectors ?? []).map((c) => c.name),
    ),
  );
}
