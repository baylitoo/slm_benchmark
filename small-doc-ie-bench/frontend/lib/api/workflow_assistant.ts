// Workflow assistant (POST /v1/workflows/assistant as SSE,
// GET /v1/workflows/assistant/models).

import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, readBody, request, unauthorizedError } from "./core";
import type { WorkflowDefinitionInput } from "./workflows";

export type AssistantSpec = Pick<WorkflowDefinitionInput, "name" | "description" | "steps"> & {
  layout?: Record<string, unknown> | null;
};

export interface LocalAssistantModel {
  source: "local";
  deployment: string;
  model: string;
  family: string | null;
  params_b: number | null;
  context_length: number | null;
  constrained: boolean;
  recommended: boolean;
}

export interface FrontierAssistantModel {
  source: "frontier";
  upstream: string;
  kind: string;
  model: string;
}

export interface AssistantModels {
  local: LocalAssistantModel[];
  frontier: FrontierAssistantModel[];
  default: { source: "local"; deployment: string } | null;
  default_error: string | null;
}

export type AssistantModelChoice =
  | { source: "local"; deployment?: string | null }
  | { source: "frontier"; upstream: string; model?: string | null };

export interface AssistantMessage {
  role: "user" | "assistant";
  content: string;
}

export interface AssistantProblem {
  path: string;
  message: string;
  step: string | null;
  param: string | null;
  fixable: "model" | "user";
}

export interface AssistantTodo {
  step: string;
  param: string | null;
  picker: "model" | "schema" | "agent" | "connector" | null;
  help: string;
  message: string;
}

export interface AssistantChanges {
  added: string[];
  removed: string[];
  changed: string[];
}

export interface AssistantUsage {
  model: string;
  source: "local" | "frontier";
  constrained: boolean;
  attempts: number;
  valid_first_try: boolean;
  final_valid: boolean;
  complete: boolean;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
}

/** Where the user fixes a refusal: the model Catalog or the Privacy gateway. */
export type AssistantAction = "catalog" | "gateway" | null;

export interface AssistantPrefill {
  step: string;
  param: string;
  value: string;
  reason: string;
}

export type AssistantEvent =
  | { type: "status"; phase: "thinking" | "validating" | "repairing"; attempt?: number; max?: number }
  | {
      type: "spec";
      spec: AssistantSpec;
      changes: AssistantChanges;
      valid: boolean;
      complete: boolean;
      fixes: string[];
      /** Empty required params the server filled from what the platform runs. */
      prefilled?: AssistantPrefill[];
    }
  | {
      type: "explanation";
      text: string;
      steps: { id: string; kind: string; when: string | null }[];
      todo: AssistantTodo[];
    }
  | { type: "problems"; problems: AssistantProblem[] }
  | ({ type: "usage" } & AssistantUsage)
  | { type: "error"; code: string; message: string; action: AssistantAction }
  | { type: "done" };

export interface AssistantRequest {
  messages: AssistantMessage[];
  current_spec?: AssistantSpec | null;
  model: AssistantModelChoice;
  options?: { max_repairs?: number; examples?: number };
}

/** A refusal before the stream opened (no model deployed, unknown upstream...). */
export class AssistantRefusal extends ApiError {
  constructor(
    status: number,
    message: string,
    public code: string,
    public action: AssistantAction,
  ) {
    super(status, message);
    this.name = "AssistantRefusal";
  }
}

export const SECTION_LINKS: Record<"catalog" | "gateway", string> = {
  catalog: "/deploy/catalog",
  gateway: "/security/gateway",
};

export function listAssistantModels(): Promise<AssistantModels> {
  return request<AssistantModels>("/v1/workflows/assistant/models");
}

/** Streams the assistant's events to ``onEvent``; resolves once ``done`` arrives. */
export async function streamWorkflowAssistant(
  body: AssistantRequest,
  onEvent: (event: AssistantEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/v1/workflows/assistant`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...authHeader(),
      },
      body: JSON.stringify({ ...body, stream: true }),
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  if (!res.ok) {
    const payload = await readBody(res);
    if (res.status === 401) throw unauthorizedError(payload);
    const detail =
      payload && typeof payload === "object" && "detail" in payload
        ? (payload as { detail: unknown }).detail
        : null;
    if (detail && typeof detail === "object" && "code" in detail) {
      const d = detail as { code: string; message: string; action: AssistantAction };
      throw new AssistantRefusal(res.status, d.message, d.code, d.action ?? null);
    }
    throw new ApiError(res.status, typeof detail === "string" ? detail : `HTTP ${res.status}`);
  }
  if (!res.body) throw new ApiError(res.status, "empty response body");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data:")) continue;
        try {
          const event = JSON.parse(line.slice(5).trim()) as AssistantEvent;
          onEvent(event);
          if (event.type === "done") return;
        } catch {
          // A partial or malformed frame: skip it.
        }
      }
    }
  }
  throw new ApiError(502, "The assistant stream ended before it finished.");
}
