import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Schedules } from "@/components/workflows/Schedules";
import { ToastProvider } from "@/components/Toast";
import * as api from "@/lib/api/workflow_schedules";
import * as workflowsApi from "@/lib/api/workflows";
import type { WorkflowSchedule } from "@/lib/api/workflow_schedules";

vi.mock("@/lib/api/workflows", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/workflows")>();
  return { ...actual, getWorkflowDefinition: vi.fn() };
});

vi.mock("@/lib/api/workflow_schedules", () => ({
  listWorkflowSchedules: vi.fn(),
  createWorkflowSchedule: vi.fn(),
  updateWorkflowSchedule: vi.fn(),
  deleteWorkflowSchedule: vi.fn(),
  triggerWorkflowSchedule: vi.fn(),
  previewWorkflowSchedule: vi.fn(),
}));

const SCHEDULE: WorkflowSchedule = {
  id: "abc123",
  name: "Weekday intake",
  workflow: "invoice-intake",
  cron: "0 8 * * 1-5",
  timezone: "UTC",
  description: "every weekday at 08:00",
  input: {},
  enabled: true,
  next_fire_at: "2026-12-15T08:00:00+00:00",
  last_fired_at: null,
  last_run_id: null,
  last_error: null,
  created_at: "2026-12-14T10:00:00+00:00",
  updated_at: "2026-12-14T10:00:00+00:00",
};

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <ToastProvider>
        <Schedules active />
      </ToastProvider>
    </SWRConfig>,
  );
}

describe("Schedules", () => {
  beforeEach(() => {
    vi.mocked(api.listWorkflowSchedules).mockResolvedValue([SCHEDULE]);
    vi.mocked(api.triggerWorkflowSchedule).mockResolvedValue({
      schedule_id: "abc123",
      event_ids: ["evt-1"],
    });
    vi.mocked(api.previewWorkflowSchedule).mockImplementation(async (cron, timezone) => ({
      cron,
      timezone,
      description: cron === "0 * * * *" ? "every hour at :00" : "every day at 08:00",
      next_fire_times: ["2026-12-15T09:00:00+00:00", "2026-12-15T10:00:00+00:00"],
    }));
    vi.mocked(api.createWorkflowSchedule).mockResolvedValue(SCHEDULE);
  });

  it("lists schedules with their human cadence and runs one now", async () => {
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByText("Weekday intake")).toBeInTheDocument();
    expect(screen.getByText("every weekday at 08:00")).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Enable Weekday intake" })).toHaveAttribute(
      "aria-checked",
      "true",
    );

    await user.click(screen.getByRole("button", { name: /Run now/ }));
    expect(api.triggerWorkflowSchedule).toHaveBeenCalledWith("abc123");
  });

  it("creates a schedule from a preset with a live preview", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("Weekday intake");
    await user.click(screen.getByRole("button", { name: /New schedule/ }));

    await user.type(screen.getByLabelText(/Name/), "Hourly sync");
    await user.type(screen.getByLabelText(/Workflow/), "invoice-intake");
    await user.click(screen.getByRole("button", { name: "Hourly" }));
    expect(screen.getByLabelText(/Cron expression/)).toHaveValue("0 * * * *");

    const preview = screen.getByTestId("cron-preview");
    await waitFor(() => expect(preview).toHaveTextContent("every hour at :00"));
    expect(preview.querySelectorAll("li")).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "Create schedule" }));
    await waitFor(() =>
      expect(api.createWorkflowSchedule).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Hourly sync",
          workflow: "invoice-intake",
          cron: "0 * * * *",
          input: {},
          enabled: true,
        }),
      ),
    );
  });

  it("draws the target workflow only when its name is opened", async () => {
    const user = userEvent.setup();
    vi.mocked(workflowsApi.getWorkflowDefinition).mockResolvedValue({
      name: "invoice-intake",
      description: "",
      enabled: true,
      version: 1,
      created_at: null,
      updated_at: null,
      steps: [
        { id: "parse", kind: "parse", params: {} },
        { id: "extract", kind: "extract", params: {} },
      ],
    });
    renderPage();
    await screen.findByText("Weekday intake");
    expect(workflowsApi.getWorkflowDefinition).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Preview workflow invoice-intake" }));
    expect(await screen.findByRole("img", { name: "Workflow graph: parse, extract" })).toBeInTheDocument();
    expect(workflowsApi.getWorkflowDefinition).toHaveBeenCalledTimes(1);
    expect(workflowsApi.getWorkflowDefinition).toHaveBeenCalledWith("invoice-intake");
  });
});
