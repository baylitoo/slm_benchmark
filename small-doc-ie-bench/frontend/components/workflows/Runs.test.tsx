import { fireEvent, render, screen, waitFor } from "@testing-library/react";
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

vi.mock("@/lib/api/workflow_runs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/workflow_runs")>();
  return {
    ...actual,
    listWorkflowRuns: vi.fn(async () => [RUN]),
    getWorkflowRun: vi.fn(async () => RUN),
    cancelWorkflowRun: vi.fn(async () => RUN),
  };
});

import { Runs } from "./Runs";

describe("Runs", () => {
  it("lists runs and opens a step timeline with the failing step's error", async () => {
    render(<Runs active />);
    const row = await screen.findByText("invoice-intake");
    expect(screen.getByText("2.5 s")).toBeInTheDocument();
    fireEvent.click(row);
    await waitFor(() => expect(screen.getByText("wfr_1")).toBeInTheDocument());
    expect(screen.getByText("summary")).toBeInTheDocument();
    expect(screen.getByText(/lfm2\.5-350m is not ready/)).toBeInTheDocument();
    expect(screen.queryByText("Cancel run")).not.toBeInTheDocument();
  });
});
