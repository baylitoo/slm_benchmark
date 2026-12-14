// Getting started: probes that detect real platform state, plus the two inline
// "try it" calls (parse a sample PDF, detect PII in a sample sentence). Every
// probe is settled: a missing route, a server error or a network failure
// becomes "unknown", never a throw.

import { API_BASE } from "../env";
import { authHeader, getApiKey, getStudioToken } from "../apiKey";
import { ApiError, ApiUnavailable, detailOf, readBody, request, unauthorizedError } from "./core";
import {
  decisionDeploymentNames,
  embeddingDeploymentNames,
  isLiveDeployment,
  rerankerDeploymentNames,
} from "./helpers";
import { getUsageSummary } from "./observability";
import { getDeployments, getFamilies, getStore } from "./serving";

export type StepId =
  | "api-key"
  | "model"
  | "chat"
  | "parse"
  | "pii"
  | "workflow"
  | "workflow-run"
  | "schedule";

export type StepStatus = "done" | "todo" | "unknown";

export interface StepDetection {
  status: StepStatus;
  /** Short factual note, e.g. "2 live deployments". English, translated by the UI. */
  note?: string;
  vars?: Record<string, string | number>;
}

export interface OnboardingState {
  steps: Record<StepId, StepDetection>;
  /** Live chat deployment names, for the inline chat try. */
  chatModels: string[];
  /** Names of every live deployment, for the recommended-models strip. */
  deployed: string[];
}

async function settle<T>(p: Promise<T>): Promise<{ ok: true; value: T } | { ok: false; error: unknown }> {
  try {
    return { ok: true, value: await p };
  } catch (error) {
    return { ok: false, error };
  }
}

/** A list endpoint: array length, or null when unreachable or not a list. */
async function countList(path: string): Promise<number | null> {
  const r = await settle(request<unknown>(path));
  if (!r.ok) return null;
  const v = r.value as unknown;
  if (Array.isArray(v)) return v.length;
  if (v && typeof v === "object") {
    for (const key of ["items", "runs", "schedules", "workflows", "data"]) {
      const inner = (v as Record<string, unknown>)[key];
      if (Array.isArray(inner)) return inner.length;
    }
  }
  return null;
}

function listStep(count: number | null, doneNote: string): StepDetection {
  if (count === null) return { status: "unknown", note: "Not available on this server" };
  if (count > 0) return { status: "done", note: doneNote, vars: { count } };
  return { status: "todo" };
}

async function detectApiKey(): Promise<StepDetection> {
  const credential = getStudioToken() ?? getApiKey();
  if (!credential) return { status: "todo", note: "No key in this browser" };
  const r = await settle(request<unknown>("/v1/studio/api-keys"));
  if (!r.ok && r.error instanceof ApiError && r.error.status === 401) {
    return { status: "todo", note: "The stored key was rejected" };
  }
  return { status: "done", note: getStudioToken() ? "Signed-in session" : "Key stored in this browser" };
}

/** Probe every step at once. `localDone` holds steps the user completed here. */
export async function detectOnboarding(localDone: Partial<Record<StepId, string>> = {}): Promise<OnboardingState> {
  const [apiKey, deployments, store, families, usage, parseAvail, piiAvail, workflows, runs, schedules] = await Promise.all([
    detectApiKey(),
    settle(getDeployments()),
    settle(getStore()),
    settle(getFamilies()),
    settle(getUsageSummary("30d")),
    settle(request<unknown>("/v1/documents/parse/strategies")),
    settle(request<unknown>("/v1/security/pii/entities")),
    countList("/v1/workflows"),
    countList("/v1/workflows/runs"),
    countList("/v1/workflows/schedules"),
  ]);

  const live = deployments.ok && Array.isArray(deployments.value) ? deployments.value.filter(isLiveDeployment) : null;
  const deployed = (live ?? []).map((d) => d.spec?.name).filter((n): n is string => !!n);
  // Embedding, reranker and decision models can run on llama_cpp too; only the
  // store family tells them apart from chat models.
  const storeList = store.ok ? store.value : null;
  const familyList = families.ok ? families.value : null;
  const all = deployments.ok && Array.isArray(deployments.value) ? deployments.value : [];
  const notChat = new Set([
    ...embeddingDeploymentNames(storeList, familyList),
    ...rerankerDeploymentNames(storeList, familyList),
    ...decisionDeploymentNames(storeList),
    ...all
      .filter((d) => ["encoder", "dense_embedding"].includes(String(d.spec?.launch?.runtime ?? "")))
      .map((d) => d.spec?.name ?? ""),
  ]);
  const chatModels = deployed.filter((n) => !notChat.has(n));

  const model: StepDetection =
    live === null
      ? { status: "unknown", note: "Not available on this server" }
      : live.length > 0
        ? { status: "done", note: live.length === 1 ? "{count} live deployment" : "{count} live deployments", vars: { count: live.length } }
        : { status: "todo" };

  // The usage ledger has no per-surface split: count successful requests to
  // chat-capable deployments only, so embeddings or failed calls never count.
  const requests =
    usage.ok && Array.isArray(usage.value?.deployments)
      ? usage.value.deployments
          .filter((d) => !notChat.has(d.deployment))
          .reduce((s, d) => s + Math.max(0, (d.requests ?? 0) - (d.errors ?? 0)), 0)
      : null;
  const chat: StepDetection = localDone.chat
    ? { status: "done", note: "Completed here" }
    : requests !== null && requests > 0
      ? { status: "done", note: "{count} successful requests in the last 30 days", vars: { count: requests } }
      : live === null && requests === null
        ? { status: "unknown", note: "Not available on this server" }
        : { status: "todo" };

  const local = (id: StepId, available: boolean): StepDetection =>
    localDone[id]
      ? { status: "done", note: "Completed here" }
      : available
        ? { status: "todo" }
        : { status: "unknown", note: "Not available on this server" };

  return {
    steps: {
      "api-key": apiKey,
      model,
      chat,
      parse: local("parse", parseAvail.ok),
      pii: local("pii", piiAvail.ok),
      workflow: listStep(workflows, "{count} saved"),
      "workflow-run": listStep(runs, "{count} runs"),
      schedule: listStep(schedules, "{count} schedules"),
    },
    chatModels,
    deployed,
  };
}

// ---------------------------------------------------------------------------
// Inline tries
// ---------------------------------------------------------------------------

export interface PiiSpan {
  type: string;
  /** Code-point offsets into the analyzed text. */
  start: number;
  end: number;
  text: string;
  score: number;
}

export async function tryPiiDetect(text: string): Promise<PiiSpan[]> {
  const res = await request<{ results?: { spans?: PiiSpan[] }[] }>("/v1/security/pii/detect", {
    method: "POST",
    body: JSON.stringify({ text }),
  });
  return res?.results?.[0]?.spans ?? [];
}

/** Split `text` into plain and highlighted segments by code-point spans. */
export function highlightSegments(text: string, spans: PiiSpan[]): { text: string; type?: string }[] {
  const chars = Array.from(text);
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  const out: { text: string; type?: string }[] = [];
  let pos = 0;
  for (const s of sorted) {
    const start = Math.max(pos, Math.min(s.start, chars.length));
    const end = Math.min(Math.max(s.end, start), chars.length);
    if (end <= start) continue;
    if (start > pos) out.push({ text: chars.slice(pos, start).join("") });
    out.push({ text: chars.slice(start, end).join(""), type: s.type });
    pos = end;
  }
  if (pos < chars.length) out.push({ text: chars.slice(pos).join("") });
  return out;
}

function pdfEscape(line: string): string {
  return line.replace(/[^\x20-\x7e]/g, "?").replace(/([\\()])/g, "\\$1");
}

/** A minimal one-page text PDF (Helvetica, ASCII) built in the browser. */
export function makeSamplePdf(text: string): Blob {
  const lines = text
    .split(/\r?\n/)
    .flatMap((l) => (l.length > 90 ? l.match(/.{1,90}(\s|$)|.{1,90}/g) ?? [l] : [l]))
    .slice(0, 50);
  const stream = ["BT", "/F1 11 Tf", "14 TL", "56 780 Td", ...lines.map((l) => `(${pdfEscape(l.trimEnd())}) '`), "ET"].join("\n");
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`,
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ];
  // Every character is ASCII, so string length equals byte length.
  let body = "%PDF-1.4\n";
  const offsets: number[] = [];
  objects.forEach((obj, i) => {
    offsets.push(body.length);
    body += `${i + 1} 0 obj\n${obj}\nendobj\n`;
  });
  const xref = body.length;
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  body += offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("");
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return new Blob([body], { type: "application/pdf" });
}

interface ParseStrategyLite {
  id: string;
  available?: boolean;
  accepts?: string[];
  default?: boolean;
  engine?: string;
}

async function pickPdfStrategy(): Promise<string | null> {
  const r = await settle(request<ParseStrategyLite[]>("/v1/documents/parse/strategies"));
  if (!r.ok || !Array.isArray(r.value)) return null;
  const usable = r.value.filter((s) => s.available !== false && (!s.accepts || s.accepts.includes(".pdf")));
  // A library strategy reads a text PDF instantly; a served model may be cold.
  const library = usable.filter((s) => s.engine !== "served_model");
  return (library.find((s) => s.default) ?? library[0] ?? usable.find((s) => s.default) ?? usable[0])?.id ?? null;
}

export interface ParseTryResult {
  text: string;
  pageCount: number;
  strategy: string;
  latencyMs: number | null;
}

export async function tryParse(text: string): Promise<ParseTryResult> {
  const form = new FormData();
  form.append("file", new File([makeSamplePdf(text)], "sample.pdf", { type: "application/pdf" }));
  const strategy = await pickPdfStrategy();
  if (strategy) form.append("strategy", strategy);
  form.append("formats", "text");
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/v1/documents/parse`, {
      method: "POST",
      body: form,
      headers: { Accept: "application/json", ...authHeader() },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = (await readBody(res)) as {
    text?: string | null;
    page_count?: number;
    strategy?: string;
    latency_ms?: number;
    pages?: { text?: string | null }[];
  } | null;
  if (res.status === 401) throw unauthorizedError(body);
  if (!res.ok) {
    if (res.status === 404 || res.status === 501) throw new ApiUnavailable(res.status, detailOf(body, "Endpoint not available"));
    throw new ApiError(res.status, detailOf(body, `Parse failed (HTTP ${res.status})`));
  }
  const pageText = (body?.pages ?? []).map((p) => p.text ?? "").join("\n");
  return {
    text: (body?.text ?? pageText).trim(),
    pageCount: body?.page_count ?? 1,
    strategy: body?.strategy ?? strategy ?? "",
    latencyMs: body?.latency_ms ?? null,
  };
}
