import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { WorkflowRun } from "@/lib/api/workflow_runs";

const RUN: WorkflowRun = {
  id: "wfr_1",
  workflow: "invoice-intake",
  status: "failed",
  trigger: "manual",
  input: { text: "INV-7" },
  created_at: "2026-12-14T10:00:00Z",
  finished_at: "2026-12-14T10:00:02.500Z",
  steps: [
    {
      id: "extract",
      status: "succeeded",
      output: { data: { total: 42.5 } },
      started_at: "2026-12-14T10:00:00Z",
      finished_at: "2026-12-14T10:00:02Z",
    },
    {
      id: "summary",
      status: "failed",
      error: "chat failed (HTTP 502): deployment lfm2.5-350m is not ready",
      started_at: "2026-12-14T10:00:02Z",
      finished_at: "2026-12-14T10:00:02.500Z",
    },
  ],
};

const TEST_RUN: WorkflowRun = {
  id: "wfr_2",
  workflow: "contract-review",
  status: "succeeded",
  trigger: "manual",
  input: {},
  dry_run: true,
  created_at: "2026-12-14T11:00:00Z",
  finished_at: "2026-12-14T11:00:01Z",
  steps: [
    { id: "check", status: "succeeded", output: { verdict: "block" } },
    {
      id: "escalate",
      status: "skipped",
      reason: "condition not met: {{steps.check.output.verdict}} == allow",
    },
    {
      id: "notify",
      status: "skipped",
      reason: "dry run: this step writes outside the platform, so it was not sent",
      output: { simulated: true, would_send: { url: "https://hooks.example.com/in" } },
    },
  ],
};

vi.mock("@/lib/api/workflow_runs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/workflow_runs")>();
  return {
    ...actual,
    listWorkflowRuns: vi.fn(async (filters?: { includeDryRuns?: boolean }) =>
      filters?.includeDryRuns ? [RUN, TEST_RUN] : [RUN],
    ),
    getWorkflowRun: vi.fn(async (id: string) => (id === "wfr_2" ? TEST_RUN : RUN)),
    cancelWorkflowRun: vi.fn(async () => RUN),
  };
});

vi.mock("@/lib/api/workflows", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/workflows")>();
  const { ApiError } = await import("@/lib/api/core");
  return {
    ...actual,
    getWorkflowDefinition: vi.fn(async (name: string) => {
      if (name !== "contract-review") throw new ApiError(404, "workflow not found");
      return {
        name,
        description: "",
        enabled: true,
        version: 3,
        created_at: null,
        updated_at: null,
        steps: [
          { id: "check", kind: "guardrails", params: {} },
          { id: "escalate", kind: "chat", params: {}, when: "{{steps.check.output.verdict}} == allow" },
          { id: "notify", kind: "http", params: {}, needs: ["check"] },
          { id: "archive", kind: "deliver", params: {}, needs: ["notify"] },
        ],
      };
    }),
  };
});

import { Runs, definitionMatchesRun, runPreview } from "./Runs";

describe("Runs", () => {
  it("lists runs and opens a step timeline with the failing step's error", async () => {
    render(<Runs active />);
    const row = await screen.findByText("invoice-intake");
    expect(screen.getByText("2.5 s")).toBeInTheDocument();
    fireEvent.click(row);
    await waitFor(() => expect(screen.getByText("wfr_1")).toBeInTheDocument());
    expect(screen.getAllByText("summary").length).toBeGreaterThan(0);
    expect(screen.getByText(/lfm2\.5-350m is not ready/)).toBeInTheDocument();
    expect(screen.queryByText("Cancel run")).not.toBeInTheDocument();
  });

  it("shows test runs on request, with skipped and simulated steps and why", async () => {
    render(<Runs active />);
    await screen.findByText("invoice-intake");
    expect(screen.queryByText("contract-review")).not.toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Include test runs"));
    fireEvent.click(await screen.findByText("contract-review"));
    await waitFor(() => expect(screen.getByText("wfr_2")).toBeInTheDocument());
    expect(screen.getAllByText("Test run").length).toBeGreaterThan(0);
    expect(screen.getByText("skipped")).toBeInTheDocument();
    expect(screen.getByText("simulated")).toBeInTheDocument();
    expect(screen.getByText(/condition not met/)).toBeInTheDocument();
    expect(screen.getByText(/writes outside the platform/)).toBeInTheDocument();
  });

  it("draws the workflow graph in the sheet with each step's status from the run", async () => {
    render(<Runs active />);
    await screen.findByText("invoice-intake");
    fireEvent.click(screen.getByLabelText("Include test runs"));
    fireEvent.click(await screen.findByText("contract-review"));
    const graph = await screen.findByRole("img", { name: /Workflow graph: check, escalate, notify, archive/ });
    expect(within(graph).getByTitle("check · Succeeded")).toBeInTheDocument();
    expect(within(graph).getByTitle("escalate · Skipped")).toBeInTheDocument();
    expect(within(graph).getByTitle("notify · Simulated")).toBeInTheDocument();
    // Never reported by the executor: derived from the finished run.
    expect(within(graph).getByTitle("archive · Skipped")).toBeInTheDocument();
  });

  it("falls back to the reported steps when the workflow definition is gone", async () => {
    render(<Runs active />);
    fireEvent.click(await screen.findByText("invoice-intake"));
    const graph = await screen.findByRole("img", { name: /Workflow graph: extract, summary/ });
    expect(within(graph).getByTitle("extract · Succeeded")).toBeInTheDocument();
    expect(within(graph).getByTitle("summary · Failed")).toBeInTheDocument();
    expect(screen.getByText(/saved workflow is missing or was edited/)).toBeInTheDocument();
  });

  it("does not draw a run on a definition edited since, or missing one of its steps", () => {
    const saved = [
      { id: "extract", kind: "extract" },
      { id: "summary", kind: "chat" },
      { id: "deliver", kind: "deliver" },
    ];
    expect(definitionMatchesRun(RUN, saved, null)).toBe(true);
    expect(definitionMatchesRun(RUN, saved, "2026-12-14T09:00:00Z")).toBe(true);
    expect(definitionMatchesRun(RUN, saved, "2026-12-14T10:30:00Z")).toBe(false);
    // "summary" was renamed after the run: the failed step must stay visible.
    const renamed = [saved[0], { id: "recap", kind: "chat" }];
    expect(definitionMatchesRun(RUN, renamed, null)).toBe(false);
    const drawn = runPreview(RUN, null);
    expect(drawn.steps.map((step) => step.id)).toEqual(["extract", "summary"]);
    expect(drawn.statuses).toEqual({ extract: "succeeded", summary: "failed" });
  });
});
