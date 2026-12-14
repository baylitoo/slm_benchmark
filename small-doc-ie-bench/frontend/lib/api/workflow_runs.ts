// Workflow runs (POST /v1/workflows/{name}/runs, GET /v1/workflows/runs[/{id}],
// POST /v1/workflows/runs/{id}/cancel).

import { request } from "./core";

export type WorkflowRunStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

/** A step can also be skipped: its condition was not met, what it needs was skipped, or a dry run simulated it. */
export type WorkflowStepStatus = WorkflowRunStatus | "skipped";

export interface WorkflowStepResult {
  id: string;
  status: WorkflowStepStatus;
  output?: unknown;
  error?: string | null;
  /** Why a skipped step did not run. */
  reason?: string | null;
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
  /** Steps that write outside the platform were simulated, not sent. */
  dry_run?: boolean;
}

export interface StartWorkflowRunResponse {
  run_id: string;
  status: WorkflowRunStatus;
  mode: "inngest" | "inline";
}

export const ACTIVE_RUN_STATUSES: WorkflowRunStatus[] = ["queued", "running"];

export function listWorkflowRuns(
  filters: { workflow?: string; status?: WorkflowRunStatus | ""; includeDryRuns?: boolean } = {},
): Promise<WorkflowRun[]> {
  const params = new URLSearchParams();
  if (filters.workflow) params.set("workflow", filters.workflow);
  if (filters.status) params.set("status", filters.status);
  if (filters.includeDryRuns) params.set("include_dry_runs", "true");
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
  body: { input?: Record<string, unknown>; spec?: Record<string, unknown>; dryRun?: boolean } = {},
): Promise<StartWorkflowRunResponse> {
  return request<StartWorkflowRunResponse>(`/v1/workflows/${encodeURIComponent(name)}/runs`, {
    method: "POST",
    body: JSON.stringify({
      input: body.input ?? {},
      spec: body.spec,
      trigger: "manual",
      dry_run: body.dryRun ?? false,
    }),
  });
}
