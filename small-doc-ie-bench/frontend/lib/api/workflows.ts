// Workflow definitions (GET/POST/PUT/DELETE /v1/workflows, /steps, /validate).
// Runs and their history live in ./workflow_runs.ts.

import { request } from "./core";

export type WorkflowStepKind =
  | "parse"
  | "chunk"
  | "embed"
  | "extract"
  | "pii_detect"
  | "anonymize"
  | "guardrails"
  | "chat"
  | "agent"
  | "http";

export interface WorkflowStep {
  id: string;
  kind: WorkflowStepKind;
  params: Record<string, unknown>;
}

export interface WorkflowDefinitionInput {
  name: string;
  description: string;
  steps: WorkflowStep[];
  enabled: boolean;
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
  | "string_list";

export interface StepParamInfo {
  name: string;
  type: StepParamType;
  required: boolean;
  default: unknown;
  help: string;
  options: string[];
}

export interface StepKindInfo {
  kind: WorkflowStepKind;
  label: string;
  category: "documents" | "security" | "inference" | "integration";
  description: string;
  params: StepParamInfo[];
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

/** Starts a run (POST /v1/workflows/{name}/runs). Throws ApiUnavailable while no executor is mounted. */
export function startWorkflowDefinitionRun(
  name: string,
  input: Record<string, unknown> = {},
): Promise<{ id?: string; run_id?: string; status?: string }> {
  return request(`${path(name)}/runs`, {
    method: "POST",
    body: JSON.stringify({ input, trigger: "manual" }),
  });
}
