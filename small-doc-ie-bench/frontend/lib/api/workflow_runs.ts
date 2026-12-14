// Workflow runs (POST /v1/workflows/{name}/runs, GET /v1/workflows/runs[/{id}],
// POST /v1/workflows/runs/{id}/cancel).

import { request } from "./core";

export type WorkflowRunStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface WorkflowStepResult {
  id: string;
  status: WorkflowRunStatus;
  output?: unknown;
  error?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface WorkflowRun {
  id: string;
  workflow: string;
  status: WorkflowRunStatus;
  trigger: string;
  input: Record<string, unknown>;
  steps: WorkflowStepResult[];
  created_at: string;
  finished_at?: string | null;
}

export interface StartWorkflowRunResponse {
  run_id: string;
  status: WorkflowRunStatus;
  mode: "inngest" | "inline";
}

export const ACTIVE_RUN_STATUSES: WorkflowRunStatus[] = ["queued", "running"];

export function listWorkflowRuns(
  filters: { workflow?: string; status?: WorkflowRunStatus | "" } = {},
): Promise<WorkflowRun[]> {
  const params = new URLSearchParams();
  if (filters.workflow) params.set("workflow", filters.workflow);
  if (filters.status) params.set("status", filters.status);
  const query = params.toString();
  return request<WorkflowRun[]>(`/v1/workflows/runs${query ? `?${query}` : ""}`);
}

export function getWorkflowRun(id: string): Promise<WorkflowRun> {
  return request<WorkflowRun>(`/v1/workflows/runs/${encodeURIComponent(id)}`);
}

export function cancelWorkflowRun(id: string): Promise<WorkflowRun> {
  return request<WorkflowRun>(`/v1/workflows/runs/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
  });
}

export function startWorkflowRun(
  name: string,
  body: { input?: Record<string, unknown>; spec?: Record<string, unknown> } = {},
): Promise<StartWorkflowRunResponse> {
  return request<StartWorkflowRunResponse>(`/v1/workflows/${encodeURIComponent(name)}/runs`, {
    method: "POST",
    body: JSON.stringify({ input: body.input ?? {}, spec: body.spec, trigger: "manual" }),
  });
}
