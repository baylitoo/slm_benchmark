import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api/workflows";
import type { WorkflowDefinitionInput } from "@/lib/api/workflows";
import { TEST_CATALOG, installCanvasStubs } from "./testing";
import { WorkflowCanvasEditor, type EditorSlotApi } from "./WorkflowCanvasEditor";

vi.mock("@/lib/api/workflows", () => ({
  createWorkflowDefinition: vi.fn(),
  updateWorkflowDefinition: vi.fn(),
  validateWorkflowDefinition: vi.fn(),
  startWorkflowRun: vi.fn(),
  getWorkflowRun: vi.fn(),
  listWorkflowRunsIfAvailable: vi.fn().mockResolvedValue(null),
  listSchedulesIfAvailable: vi.fn().mockResolvedValue(null),
  listTriggersIfAvailable: vi.fn().mockResolvedValue(null),
  listTemplatesIfAvailable: vi.fn().mockResolvedValue(null),
  getWorkflowTemplate: vi.fn(),
  listConnectorNamesIfAvailable: vi.fn().mockResolvedValue(null),
}));
vi.mock("@/lib/api/serving", () => ({ getDeployments: vi.fn().mockResolvedValue([]) }));
vi.mock("@/lib/api/modelProfiles", () => ({ listModelProfiles: vi.fn().mockResolvedValue([]) }));
vi.mock("@/lib/api/schemas", () => ({
  listSchemas: vi.fn().mockResolvedValue([]),
  listDynamicSchemas: vi.fn().mockResolvedValue([]),
}));
vi.mock("@/lib/api/agents", () => ({ getAgents: vi.fn().mockResolvedValue([]) }));

const SAVED: WorkflowDefinitionInput = {
  name: "invoice-intake",
  description: "Parse, extract",
  enabled: true,
  steps: [
    { id: "parse", kind: "parse", params: { document: "{{input.document}}" } },
    {
      id: "extract",
      kind: "extract",
      params: { schema: "invoice", model: "nuextract3", input: "{{steps.parse.output}}" },
    },
  ],
};

const PROPOSAL: WorkflowDefinitionInput = {
  ...SAVED,
  steps: [
    ...SAVED.steps,
    {
      id: "big_invoice",
      kind: "condition",
      needs: ["extract"],
      params: {
        branches: [{ name: "review", when: "{{steps.extract.output.data.total}} > 10000" }],
      },
    },
    {
      id: "summary",
      kind: "chat",
      needs: ["big_invoice"],
      when: "{{steps.big_invoice.output.branch}} == review",
      params: { model: "lfm2.5-350m", prompt: "Summarise {{steps.extract.output}}" },
    },
  ],
};

function Panel({ spec, preview, apply, previewing }: EditorSlotApi) {
  return (
    <div>
      <p data-testid="slot-steps">{spec.steps.map((s) => s.id).join(",")}</p>
      <p data-testid="slot-previewing">{previewing ? "yes" : "no"}</p>
      <button onClick={() => preview(PROPOSAL)}>Propose</button>
      <button onClick={() => apply(PROPOSAL)}>Apply directly</button>
    </div>
  );
}

function renderEditor(props: Partial<Parameters<typeof WorkflowCanvasEditor>[0]> = {}) {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <WorkflowCanvasEditor
        initial={SAVED}
        version={3}
        catalog={TEST_CATALOG}
        active
        onClose={vi.fn()}
        onSaved={vi.fn()}
        assistantSlot={(slot) => <Panel {...slot} />}
        {...props}
      />
    </SWRConfig>,
  );
}

vi.setConfig({ testTimeout: 30_000 });
beforeAll(installCanvasStubs);

describe("proposal preview", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.mocked(api.validateWorkflowDefinition).mockResolvedValue({ valid: true, errors: [] });
  });

  it("draws a proposal read-only, and discarding it restores the workflow untouched", async () => {
    const user = userEvent.setup();
    renderEditor();
    await screen.findByTestId("step-extract");
    expect(screen.queryByTestId("assistant-slot")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Assistant" }));
    const slot = screen.getByRole("complementary", { name: "Assistant" });
    expect(within(slot).getByTestId("slot-steps")).toHaveTextContent("parse,extract");

    await user.click(within(slot).getByRole("button", { name: "Propose" }));
    const banner = await screen.findByTestId("proposal-banner");
    expect(within(banner).getByText("Previewing a proposal")).toBeInTheDocument();
    expect(await screen.findByTestId("step-big_invoice")).toBeInTheDocument();
    expect(screen.getByTestId("step-summary")).toBeInTheDocument();
    // Read-only: nothing to add, rename or undo, and the workflow itself is unchanged.
    expect(screen.queryByLabelText("Add a step after summary")).toBeNull();
    expect(screen.queryByRole("toolbar", { name: "Edit" })).toBeNull();
    expect(screen.getByTestId("slot-steps")).toHaveTextContent("parse,extract");
    expect(screen.getByTestId("slot-previewing")).toHaveTextContent("yes");
    expect(screen.queryByText("Unsaved changes")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Add step: Chunk text" }));
    expect(screen.queryByTestId("step-chunk")).toBeNull();
    // Controls outside the canvas cannot change the workflow behind the proposal either.
    await user.click(screen.getByRole("button", { name: "Sticky note" }));
    await user.type(screen.getByLabelText("Workflow description"), " edited");
    expect(screen.queryByLabelText("Note")).toBeNull();

    await user.click(within(banner).getByRole("button", { name: "Discard" }));
    await waitFor(() => expect(screen.queryByTestId("step-big_invoice")).toBeNull());
    expect(screen.getByTestId("step-extract")).toBeInTheDocument();
    expect(screen.queryByTestId("proposal-banner")).toBeNull();
    expect(screen.queryByText("Unsaved changes")).toBeNull();
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
    // The preview never reached the draft kept on this device.
    await new Promise((resolve) => setTimeout(resolve, 500));
    const keys = Object.keys(window.localStorage);
    expect(keys.filter((key) => key !== "adbi.workflows.assistantOpen")).toEqual([]);
  });

  it("applies a proposal as one undo step", async () => {
    const user = userEvent.setup();
    renderEditor();
    await screen.findByTestId("step-extract");
    await user.click(screen.getByRole("button", { name: "Assistant" }));
    await user.click(screen.getByRole("button", { name: "Propose" }));
    await user.click(
      within(await screen.findByTestId("proposal-banner")).getByRole("button", { name: "Apply" }),
    );

    await waitFor(() => expect(screen.queryByTestId("proposal-banner")).toBeNull());
    expect(await screen.findByTestId("step-summary")).toBeInTheDocument();
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    expect(screen.getByTestId("slot-steps")).toHaveTextContent("parse,extract,big_invoice,summary");
    expect(screen.getByLabelText("Add a step after summary")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    await waitFor(() => expect(screen.queryByTestId("step-summary")).toBeNull());
    expect(screen.getByTestId("slot-steps")).toHaveTextContent("parse,extract");
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  it("previews a proposal the caller owns and reports what the user chose", async () => {
    const user = userEvent.setup();
    const onPreviewApply = vi.fn();
    const onPreviewDiscard = vi.fn();
    renderEditor({ previewSpec: PROPOSAL, onPreviewApply, onPreviewDiscard, assistantSlot: undefined });
    const banner = await screen.findByTestId("proposal-banner");
    expect(await screen.findByTestId("step-big_invoice")).toBeInTheDocument();
    expect(screen.queryByTestId("assistant-slot")).toBeNull();
    await user.click(within(banner).getByRole("button", { name: "Discard" }));
    expect(onPreviewDiscard).toHaveBeenCalledTimes(1);
    await user.click(within(banner).getByRole("button", { name: "Apply" }));
    expect(onPreviewApply).toHaveBeenCalledWith(PROPOSAL);
  });
});

describe("editor header", () => {
  it("holds the canvas edit toolbar, which still edits the canvas", async () => {
    const user = userEvent.setup();
    renderEditor();
    await screen.findByTestId("step-extract");
    const toolbar = screen.getByRole("toolbar", { name: "Edit" });
    expect(toolbar.closest("header")).not.toBeNull();
    expect(toolbar.closest(".react-flow")).toBeNull();
    await user.click(within(toolbar).getByRole("button", { name: "Add a sticky note" }));
    expect(await screen.findByLabelText("Note")).toBeInTheDocument();
    expect(within(toolbar).getByRole("button", { name: "Undo" })).toBeEnabled();
  });
});
