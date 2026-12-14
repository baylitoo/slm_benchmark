import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Builder } from "@/components/workflows/Builder";
import { ApiUnavailable } from "@/lib/api/core";
import * as api from "@/lib/api/workflows";
import type { StepKindInfo } from "@/lib/api/workflows";

vi.mock("@/lib/api/workflows", () => ({
  listWorkflowDefinitions: vi.fn(),
  listWorkflowStepKinds: vi.fn(),
  getWorkflowDefinition: vi.fn(),
  createWorkflowDefinition: vi.fn(),
  updateWorkflowDefinition: vi.fn(),
  deleteWorkflowDefinition: vi.fn(),
  validateWorkflowDefinition: vi.fn(),
  startWorkflowDefinitionRun: vi.fn(),
}));

const input = { name: "input", type: "template", required: false, default: null, help: "", options: [] };
const CATALOG: StepKindInfo[] = [
  {
    kind: "parse",
    label: "Parse document",
    category: "documents",
    description: "",
    params: [
      { name: "strategy", type: "select", required: false, default: "auto", help: "", options: ["auto", "ocr"] },
      { ...input, name: "document" },
    ],
  },
  {
    kind: "extract",
    label: "Extract fields",
    category: "documents",
    description: "",
    params: [
      { name: "schema", type: "string", required: true, default: null, help: "", options: [] },
      { name: "model", type: "string", required: true, default: null, help: "", options: [] },
      input,
    ],
  },
  {
    kind: "anonymize",
    label: "Anonymize",
    category: "security",
    description: "",
    params: [
      { name: "operators", type: "select", required: false, default: "replace", help: "", options: ["replace", "mask"] },
      { name: "reversible", type: "boolean", required: false, default: false, help: "Reversible", options: [] },
      input,
    ],
  },
  {
    kind: "guardrails",
    label: "Guardrails",
    category: "security",
    description: "",
    params: [{ name: "checks", type: "string_list", required: false, default: [], help: "", options: [] }],
  },
] as StepKindInfo[];

function renderBuilder() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Builder active />
    </SWRConfig>,
  );
}

describe("Builder", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.listWorkflowDefinitions).mockResolvedValue([]);
    vi.mocked(api.listWorkflowStepKinds).mockResolvedValue(CATALOG);
    vi.mocked(api.validateWorkflowDefinition).mockResolvedValue({ valid: true, errors: [] });
    vi.mocked(api.createWorkflowDefinition).mockImplementation(async (spec) => ({
      ...spec,
      version: 1,
      created_at: null,
      updated_at: null,
    }));
  });

  it("saves a starter template and degrades Run when no executor exists", async () => {
    const user = userEvent.setup();
    vi.mocked(api.startWorkflowDefinitionRun).mockRejectedValue(new ApiUnavailable(404));
    renderBuilder();

    expect(await screen.findByText("No workflows yet")).toBeInTheDocument();
    const card = screen.getByText("Invoice intake").closest("section")!;
    await waitFor(() => expect(within(card).getByRole("button", { name: "Use template" })).toBeEnabled());
    await user.click(within(card).getByRole("button", { name: "Use template" }));

    expect(screen.getByTestId("step-parse")).toBeInTheDocument();
    expect(screen.getByTestId("step-extract")).toBeInTheDocument();
    // Earlier-step hint chips are offered on later steps only.
    expect(within(screen.getByTestId("step-anonymize")).getAllByText("{{steps.extract.output}}").length).toBeGreaterThan(0);
    expect(within(screen.getByTestId("step-parse")).queryByText(/\{\{steps\./)).toBeNull();

    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.createWorkflowDefinition).toHaveBeenCalledTimes(1));
    const saved = vi.mocked(api.createWorkflowDefinition).mock.calls[0][0];
    expect(saved.name).toBe("invoice-intake");
    expect(saved.steps.map((s) => s.kind)).toEqual(["parse", "extract", "anonymize"]);
    expect(await screen.findByText("Saved version 1.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(
      await screen.findByText("The workflow executor is not available yet on this server."),
    ).toBeInTheDocument();
  });

  it("shows validation errors and does not save", async () => {
    const user = userEvent.setup();
    vi.mocked(api.validateWorkflowDefinition).mockResolvedValue({
      valid: false,
      errors: [{ path: "steps[0].params", message: "{{steps.chunk}} does not name an earlier step" }],
    });
    renderBuilder();

    const button = await screen.findByRole("button", { name: "New workflow" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await user.type(screen.getByLabelText(/Name/), "draft");
    await user.click(screen.getByRole("button", { name: "Add step" }));
    expect(screen.getByTestId("step-parse")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("{{steps.chunk}} does not name an earlier step")).toBeInTheDocument();
    expect(api.createWorkflowDefinition).not.toHaveBeenCalled();
  });

  it("keeps list params editable across commas", async () => {
    const user = userEvent.setup();
    renderBuilder();

    const button = await screen.findByRole("button", { name: "New workflow" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await user.type(screen.getByLabelText(/Name/), "screen-input");
    await user.selectOptions(screen.getByLabelText("Add a step"), "guardrails");
    await user.click(screen.getByRole("button", { name: "Add step" }));
    await user.type(screen.getByLabelText("checks"), "prompt_injection, jailbreak");
    expect(screen.getByLabelText("checks")).toHaveValue("prompt_injection, jailbreak");

    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.createWorkflowDefinition).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.createWorkflowDefinition).mock.calls[0][0].steps[0].params).toEqual({
      checks: ["prompt_injection", "jailbreak"],
    });
  });
  it("keeps malformed JSON steps in the JSON view instead of crashing the form", async () => {
    const user = userEvent.setup();
    renderBuilder();

    const button = await screen.findByRole("button", { name: "New workflow" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await user.click(screen.getByRole("button", { name: "JSON" }));
    const area = screen.getByLabelText("Workflow JSON");
    await user.clear(area);
    await user.paste('{"name":"demo","steps":[null]}');
    await user.click(screen.getByRole("button", { name: "Form" }));

    expect(
      screen.getByText("Step 1 needs a string id, a string kind and an object of params."),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Workflow JSON")).toBeInTheDocument();
  });

  it("runs the saved (trimmed) name after creating a workflow", async () => {
    const user = userEvent.setup();
    vi.mocked(api.startWorkflowDefinitionRun).mockResolvedValue({ id: "r1" } as never);
    renderBuilder();

    const button = await screen.findByRole("button", { name: "New workflow" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    await user.type(screen.getByLabelText(/Name/), " draft ");
    await user.click(screen.getByRole("button", { name: "Add step" }));
    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.createWorkflowDefinition).toHaveBeenCalledTimes(1));

    await user.click(await screen.findByRole("button", { name: "Run" }));
    await waitFor(() => expect(api.startWorkflowDefinitionRun).toHaveBeenCalledWith("draft"));
  });
});
