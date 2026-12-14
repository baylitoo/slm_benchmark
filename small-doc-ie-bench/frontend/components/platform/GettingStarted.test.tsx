import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { detectOnboarding, highlightSegments, makeSamplePdf } from "@/lib/api/onboarding";
import { GettingStarted } from "./GettingStarted";
import { computeProgress } from "./onboarding/steps";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }) }));

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const LIVE = [{ spec: { name: "lfm2.5-350m", launch: { runtime: "llama_cpp" } }, state: "ready", endpoint: "http://127.0.0.1:8081" }];

function stubFetch(handler: (path: string, init?: RequestInit) => Response) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => handler(String(input), init));
  vi.stubGlobal("fetch", fn);
  return fn;
}

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  push.mockReset();
});
afterEach(() => vi.unstubAllGlobals());

describe("detectOnboarding", () => {
  it("reports done from real state and unknown for failing endpoints", async () => {
    window.localStorage.setItem("docie:api-key", "sk-test");
    stubFetch((path) => {
      if (path.endsWith("/v1/studio/api-keys")) return json({ keys: [] });
      if (path.includes("/v1/serving/deployments")) return json(LIVE);
      if (path.includes("/v1/studio/usage")) return json({ window: "30d", deployments: [{ deployment: "lfm2.5-350m", requests: 12 }] });
      if (path.endsWith("/v1/workflows")) return json([{ name: "invoice-intake" }]);
      if (path.endsWith("/v1/workflows/runs")) return json({ detail: "boom" }, 500);
      if (path.endsWith("/v1/workflows/schedules")) return json([]);
      return json({ detail: "Not Found" }, 404);
    });
    const state = await detectOnboarding({ pii: "2026-12-01T00:00:00Z" });
    expect(state.steps["api-key"].status).toBe("done");
    expect(state.steps.model.status).toBe("done");
    expect(state.steps.chat.status).toBe("done");
    expect(state.steps.workflow.status).toBe("done");
    expect(state.steps["workflow-run"].status).toBe("unknown");
    expect(state.steps.schedule.status).toBe("todo");
    expect(state.steps.parse.status).toBe("unknown");
    expect(state.steps.pii.status).toBe("done");
    expect(state.chatModels).toEqual(["lfm2.5-350m"]);
  });

  it("offers only chat-capable deployments and counts only their successful requests", async () => {
    stubFetch((path) => {
      if (path.includes("/v1/serving/deployments")) {
        return json([
          ...LIVE,
          { spec: { name: "bge-m3", launch: { runtime: "llama_cpp" } }, state: "ready", endpoint: "http://127.0.0.1:8082" },
        ]);
      }
      if (path.endsWith("/v1/serving/store")) return json([{ name: "bge-m3", family: "bge_embedding" }]);
      if (path.endsWith("/v1/serving/families")) return json([{ name: "bge_embedding", embedding: true }]);
      if (path.includes("/v1/studio/usage")) {
        return json({
          window: "30d",
          deployments: [
            { deployment: "bge-m3", requests: 40, errors: 0 },
            { deployment: "lfm2.5-350m", requests: 3, errors: 3 },
          ],
        });
      }
      return json({ detail: "Not Found" }, 404);
    });
    const state = await detectOnboarding();
    expect(state.chatModels).toEqual(["lfm2.5-350m"]);
    expect(state.steps.chat.status).toBe("todo");
  });

  it("never throws when the server is down", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const state = await detectOnboarding();
    expect(state.steps["api-key"].status).toBe("todo");
    for (const id of ["model", "chat", "parse", "pii", "workflow", "workflow-run", "schedule"] as const) {
      expect(state.steps[id].status).toBe("unknown");
    }
  });
});

describe("computeProgress", () => {
  it("counts done over checkable steps, leaving unknown ones out", () => {
    expect(
      computeProgress({
        "api-key": { status: "done" },
        model: { status: "done" },
        chat: { status: "todo" },
        parse: { status: "unknown" },
      }),
    ).toEqual({ done: 2, total: 3, pct: 67 });
    expect(computeProgress({})).toEqual({ done: 0, total: 0, pct: 0 });
  });
});

describe("helpers", () => {
  it("highlights spans by code point, not UTF-16 unit", () => {
    const text = "😀 Mail a@b.co now";
    expect(highlightSegments(text, [{ type: "EMAIL", start: 7, end: 13, text: "a@b.co", score: 1 }])).toEqual([
      { text: "😀 Mail " },
      { text: "a@b.co", type: "EMAIL" },
      { text: " now" },
    ]);
  });

  it("builds a PDF whose xref offset points at the xref table", async () => {
    const pdf = await makeSamplePdf("Invoice (draft)\nTotal: 10 EUR").text();
    const startxref = Number(pdf.match(/startxref\n(\d+)/)?.[1]);
    expect(pdf.startsWith("%PDF-1.4")).toBe(true);
    expect(pdf.slice(startxref, startxref + 4)).toBe("xref");
    expect(pdf).toContain("(Invoice \\(draft\\)) '");
  });
});

describe("GettingStarted", () => {
  it("shows progress and runs an inline PII try with highlighted spans", async () => {
    const fetchFn = stubFetch((path, init) => {
      if (path.includes("/v1/serving/deployments")) return json(LIVE);
      if (path.includes("/v1/security/pii/entities")) return json({ analyzers: [] });
      if (path.includes("/v1/security/pii/detect") && init?.method === "POST") {
        return json({
          results: [
            {
              index: 0,
              spans: [
                { type: "PERSON", start: 15, end: 27, text: "Marie Dubois", score: 0.97, analyzer: "model" },
                { type: "EMAIL", start: 31, end: 55, text: "marie.dubois@example.com", score: 1, analyzer: "regex" },
              ],
            },
          ],
          counts: { PERSON: 1, EMAIL: 1 },
        });
      }
      if (path.endsWith("/v1/workflows")) return json([]);
      return json({ detail: "Not Found" }, 404);
    });
    render(<GettingStarted active />);

    // Checkable: api-key (todo), model (done), chat (todo), pii (todo), workflow (todo).
    await waitFor(() => expect(screen.getByTestId("progress-label")).toHaveTextContent("1 of 5 steps complete"));
    expect(screen.getByTestId("step-parse")).toHaveAttribute("data-status", "unknown");

    const piiRow = screen.getByTestId("step-pii");
    await userEvent.click(piiRow.querySelector("button[aria-expanded]") as HTMLElement);
    await userEvent.click(screen.getByRole("button", { name: "Detect PII" }));

    const result = await screen.findByTestId("pii-result");
    const marks = result.querySelectorAll("mark");
    expect(marks).toHaveLength(2);
    expect(marks[0]).toHaveAttribute("data-pii-type", "PERSON");
    expect(marks[0].textContent).toContain("Marie Dubois");
    expect(marks[1].textContent).toContain("marie.dubois@example.com");
    await waitFor(() => expect(screen.getByTestId("step-pii")).toHaveAttribute("data-status", "done"));
    expect(JSON.parse(window.localStorage.getItem("adbi:getting-started") ?? "{}").done.pii).toBeTruthy();
    expect(fetchFn.mock.calls.some(([u]) => String(u).includes("/v1/auth/session"))).toBe(false);
  });

  it("re-detects when the API key changes", async () => {
    stubFetch((path) => {
      if (path.endsWith("/v1/studio/api-keys")) return json({ keys: [] });
      return json({ detail: "Not Found" }, 404);
    });
    render(<GettingStarted active />);
    await waitFor(() => expect(screen.getByTestId("step-api-key")).toHaveAttribute("data-status", "todo"));
    window.localStorage.setItem("docie:api-key", "sk-test");
    window.dispatchEvent(new Event("docie:api-key-changed"));
    await waitFor(() => expect(screen.getByTestId("step-api-key")).toHaveAttribute("data-status", "done"));
  });

  it("navigates to the step's section", async () => {
    stubFetch(() => json({ detail: "Not Found" }, 404));
    render(<GettingStarted active />);
    await userEvent.click(screen.getAllByRole("button", { name: "Open Catalog" })[0]);
    expect(push).toHaveBeenCalledWith("/deploy/catalog");
  });
});
