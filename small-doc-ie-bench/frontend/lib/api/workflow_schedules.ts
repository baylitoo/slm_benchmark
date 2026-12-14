// Workflow schedules (/v1/workflows/schedules): cron rules that start a workflow run.

import { request } from "./core";

export interface WorkflowSchedule {
  id: string;
  name: string;
  workflow: string;
  cron: string;
  timezone: string;
  /** English rendering of the cron rule, e.g. "every weekday at 08:00". */
  description: string;
  input: Record<string, unknown>;
  enabled: boolean;
  next_fire_at: string | null;
  last_fired_at: string | null;
  last_run_id: string | null;
  last_error: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface WorkflowScheduleInput {
  name: string;
  workflow: string;
  cron: string;
  timezone: string;
  input: Record<string, unknown>;
  enabled: boolean;
}

export interface SchedulePreview {
  cron: string;
  timezone: string;
  description: string;
  next_fire_times: string[];
}

const BASE = "/v1/workflows/schedules";

export function listWorkflowSchedules(): Promise<WorkflowSchedule[]> {
  return request<WorkflowSchedule[]>(BASE);
}

export function createWorkflowSchedule(body: WorkflowScheduleInput): Promise<WorkflowSchedule> {
  return request<WorkflowSchedule>(BASE, { method: "POST", body: JSON.stringify(body) });
}

export function updateWorkflowSchedule(
  id: string,
  body: Partial<WorkflowScheduleInput>,
): Promise<WorkflowSchedule> {
  return request<WorkflowSchedule>(`${BASE}/${encodeURIComponent(id)}`, {
    method: "PUT",
    body: JSON.stringify(body),
  });
}

export function deleteWorkflowSchedule(id: string): Promise<null> {
  return request<null>(`${BASE}/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export function triggerWorkflowSchedule(
  id: string,
): Promise<{ schedule_id: string; event_ids: string[] }> {
  return request(`${BASE}/${encodeURIComponent(id)}/trigger`, { method: "POST" });
}

export function previewWorkflowSchedule(cron: string, timezone: string): Promise<SchedulePreview> {
  const q = new URLSearchParams({ cron, timezone });
  return request<SchedulePreview>(`${BASE}/preview?${q}`);
}
