// Workflow templates (GET /v1/workflows/templates[/{id}],
// POST /v1/workflows/templates/{id}/install).

import { request } from "./core";
import type { DynamicSchemaSpec } from "./schemas";

export type TemplateIndustry =
  | "finance"
  | "procurement"
  | "logistics"
  | "banking"
  | "legal"
  | "hr"
  | "support"
  | "privacy"
  | "insurance"
  | "productivity";

export interface WorkflowTemplateSummary {
  id: string;
  title: string;
  industry: TemplateIndustry;
  summary: string;
  step_kinds: string[];
  schema_names: string[];
  models: string[];
}

export interface TemplateStep {
  id: string;
  kind: string;
  params: Record<string, unknown>;
  needs?: string[] | null;
  when?: string | null;
}

export interface WorkflowTemplate {
  id: string;
  title: string;
  industry: TemplateIndustry;
  summary: string;
  description: string;
  inputs: { name: string; description: string; example: string }[];
  workflow: { name: string; description: string; steps: TemplateStep[] };
  schemas: DynamicSchemaSpec[];
  sample_output: Record<string, unknown>;
  recommended_models: { model: string; label: string; role: string }[];
}

export interface TemplateInstallResult {
  template: string;
  workflow: { name: string; description: string; steps: TemplateStep[] };
  schemas: { name: string; status: "created" | "exists" }[];
}

export function listWorkflowTemplates(): Promise<WorkflowTemplateSummary[]> {
  return request<WorkflowTemplateSummary[]>("/v1/workflows/templates");
}

export function getWorkflowTemplate(id: string): Promise<WorkflowTemplate> {
  return request<WorkflowTemplate>(`/v1/workflows/templates/${encodeURIComponent(id)}`);
}

export function installWorkflowTemplate(
  id: string,
  name?: string,
): Promise<TemplateInstallResult> {
  return request<TemplateInstallResult>(
    `/v1/workflows/templates/${encodeURIComponent(id)}/install`,
    { method: "POST", body: JSON.stringify(name ? { name } : {}) },
  );
}
