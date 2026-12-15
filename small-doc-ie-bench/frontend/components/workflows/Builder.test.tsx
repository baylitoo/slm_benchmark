import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { Builder } from "@/components/workflows/Builder";
import { ApiUnavailable } from "@/lib/api/core";
import * as api from "@/lib/api/workflows";
import type { WorkflowDefinition } from "@/lib/api/workflows";
import { TEST_CATALOG, installCanvasStubs } from "./builder/testing";

vi.mock("@/lib/api/workflows", () => ({
  listWorkflowDefinitions: vi.fn(),
  listWorkflowStepKinds: vi.fn(),
  getWorkflowDefinition: vi.fn(),
  createWorkflowDefinition: vi.fn(),
  updateWorkflowDefinition: vi.fn(),
  deleteWorkflowDefinition: vi.fn(),
  validateWorkflowDefinition: vi.fn(),
  startWorkflowRun: vi.fn(),
  getWorkflowRun: vi.fn(),
  listWorkflowRunsIfAvailable: vi.fn(),
  listSchedulesIfAvailable: vi.fn(),
  listTriggersIfAvailable: vi.fn(),
  listTemplatesIfAvailable: vi.fn(),
  getWorkflowTemplate: vi.fn(),
  listConnectorNamesIfAvailable: vi.fn(),
}));
vi.mock("@/lib/api/serving", () => ({
  getDeployments: vi.fn().mockResolvedValue([{ spec: { name: "lfm2.5-350m" } }]),
}));
vi.mock("@/lib/api/modelProfiles", () => ({
  listModelProfiles: vi.fn().mockResolvedValue([{ name: "nuextract3" }]),
}));
vi.mock("@/lib/api/schemas", () => ({
  listSchemas: vi.fn().mockResolvedValue(["invoice"]),
  listDynamicSchemas: vi.fn().mockResolvedValue([]),
}));
vi.mock("@/lib/api/agents", () => ({ getAgents: vi.fn().mockResolvedValue([]) }));

/** A workflow saved by the previous, linear builder: no `needs`, no layout. */
const SAVED: WorkflowDefinition = {
  name: "invoice-intake",
  description: "Parse, extract",
  enabled: true,
  version: 3,
  created_at: "2026-01-02T09:00:00Z",
  updated_at: "2026-01-04T09:00:00Z",
  steps: [
    { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
    {
      id: "extract",
      kind: "extract",
      params: { schema: "invoice", model: "nuextract3", input: "{{steps.parse.output}}" },
    },
    { id: "notify", kind: "http", params: { url: "https://example.test/hook" } },
  ],
};

function renderBuilder() {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <Builder active />
    </SWRConfig>,
  );
}

async function openSaved(user: ReturnType<typeof userEvent.setup>) {
  renderBuilder();
  await user.click(await screen.findByText("invoice-intake"));
  await screen.findByTestId("step-extract");
}

// The canvas mounts a real React Flow; typing through it is slow on a loaded machine.
vi.setConfig({ testTimeout: 30_000 });

beforeAll(installCanvasStubs);

describe("Builder", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    window.history.replaceState(null, "", "/workflows/builder");
    vi.mocked(api.listWorkflowDefinitions).mockResolvedValue([SAVED]);
    vi.mocked(api.listWorkflowStepKinds).mockResolvedValue(TEST_CATALOG);
    vi.mocked(api.getWorkflowDefinition).mockResolvedValue(SAVED);
    vi.mocked(api.validateWorkflowDefinition).mockResolvedValue({ valid: true, errors: [] });
    vi.mocked(api.listWorkflowRunsIfAvailable).mockResolvedValue(null);
    vi.mocked(api.listSchedulesIfAvailable).mockResolvedValue(null);
    vi.mocked(api.listTriggersIfAvailable).mockResolvedValue(null);
    vi.mocked(api.listTemplatesIfAvailable).mockResolvedValue(null);
    vi.mocked(api.listConnectorNamesIfAvailable).mockResolvedValue(null);
    vi.mocked(api.createWorkflowDefinition).mockImplementation(async (spec) => ({
      ...spec,
      version: 1,
      created_at: null,
      updated_at: null,
    }));
    vi.mocked(api.updateWorkflowDefinition).mockImplementation(async (spec) => ({
      ...spec,
      version: 4,
      created_at: null,
      updated_at: null,
    }));
  });

  it("lists workflows with their last run, and duplicates one", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listWorkflowRunsIfAvailable).mockResolvedValue([
      {
        id: "run_1",
        workflow: "invoice-intake",
        status: "succeeded",
        trigger: "schedule",
        input: {},
        steps: [],
        created_at: "2026-01-05T10:00:00Z",
      },
    ]);
    renderBuilder();

    const row = (await screen.findByText("invoice-intake")).closest("tr")!;
    expect(await within(row).findByText("Succeeded")).toBeInTheDocument();
    expect(within(row).getByText("v3")).toBeInTheDocument();

    await user.click(within(row).getByRole("button", { name: "Duplicate" }));
    await waitFor(() => expect(api.createWorkflowDefinition).toHaveBeenCalledTimes(1));
    expect(vi.mocked(api.createWorkflowDefinition).mock.calls[0][0]).toMatchObject({
      name: "invoice-intake-copy",
      enabled: false,
    });
    // Clicking an action does not open the row.
    expect(screen.queryByTestId("node-start")).toBeNull();
  });

  it("builds a new workflow on the canvas and saves it as an explicit graph", async () => {
    const user = userEvent.setup();
    renderBuilder();

    const create = await screen.findByRole("button", { name: "New workflow" });
    await waitFor(() => expect(create).toBeEnabled());
    await user.click(create);
    expect(await screen.findByTestId("node-start")).toBeInTheDocument();
    expect(window.location.search).toBe("?workflow=new");

    await user.type(screen.getByLabelText("Workflow name"), "contract-review");
    await user.click(screen.getByRole("button", { name: "Add step: Parse document" }));
    await user.click(screen.getByRole("button", { name: "Add step: Anonymize" }));
    expect(screen.getByTestId("step-parse")).toBeInTheDocument();
    expect(screen.getByTestId("step-anonymize")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.createWorkflowDefinition).toHaveBeenCalledTimes(1));
    const saved = vi.mocked(api.createWorkflowDefinition).mock.calls[0][0];
    expect(saved.name).toBe("contract-review");
    expect(saved.steps).toEqual([
      {
        id: "parse",
        kind: "parse",
        params: { strategy: "auto", document: "{{input.document}}" },
        needs: [],
      },
      {
        id: "anonymize",
        kind: "anonymize",
        params: { operators: "replace", reversible: false, input: "{{steps.parse.output}}" },
        needs: ["parse"],
      },
    ]);
    expect(saved.layout).toMatchObject({
      version: 1,
      auto: true,
      inputs: [{ name: "document", type: "file", required: true }],
      positions: {},
    });
    expect(await screen.findByText("Saved version 1.")).toBeInTheDocument();
    expect(window.location.search).toBe("?workflow=contract-review");
  });

  it("opens a linear workflow from the URL as a chain and undoes an edit", async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, "", "/workflows/builder?workflow=invoice-intake");
    renderBuilder();

    expect(await screen.findByTestId("step-notify")).toBeInTheDocument();
    expect(api.getWorkflowDefinition).toHaveBeenCalledWith("invoice-intake");
    expect(screen.getByText("Makes external writes")).toBeInTheDocument();
    expect(screen.getByText("Valid")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Add step: Chunk text" }));
    expect(screen.getByTestId("step-chunk")).toBeInTheDocument();
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    await waitFor(() => expect(screen.queryByTestId("step-chunk")).toBeNull());
    fireEvent.keyDown(window, { key: "z", ctrlKey: true, shiftKey: true });
    expect(await screen.findByTestId("step-chunk")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.updateWorkflowDefinition).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(api.updateWorkflowDefinition).mock.calls[0][0];
    expect(sent.steps.map((s) => [s.id, s.needs])).toEqual([
      ["parse", []],
      ["extract", ["parse"]],
      ["notify", ["extract"]],
      ["chunk", ["notify"]],
    ]);
  });

  it("blocks saving on problems and focuses the step of a clicked problem", async () => {
    const user = userEvent.setup();
    await openSaved(user);

    await user.click(screen.getByRole("button", { name: "Add step: Chat completion" }));
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Fix the problems listed below before saving.")).toBeInTheDocument();
    expect(api.updateWorkflowDefinition).not.toHaveBeenCalled();

    const problems = screen.getByRole("list", { name: "Problems" });
    await user.click(within(problems).getByText("“chat” needs a value for “prompt”."));
    const inspector = screen.getByRole("complementary", { name: "Inspector" });
    await waitFor(() => expect(within(inspector).getByLabelText(/^prompt/)).toHaveFocus());

    // The server's own validation is shown the same way.
    await user.type(within(inspector).getByLabelText(/^prompt/), "Summarise");
    await user.type(within(inspector).getByLabelText(/^model/), "lfm2.5-350m");
    vi.mocked(api.validateWorkflowDefinition).mockResolvedValue({
      valid: false,
      errors: [{ path: "steps[3].params.model", message: "unknown deployment" }],
    });
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(await within(screen.getByRole("list", { name: "Problems" })).findByText("chat.model: unknown deployment")).toBeInTheDocument();
    expect(api.updateWorkflowDefinition).not.toHaveBeenCalled();
  });

  it("tests the canvas as a dry run and shows the run on the nodes", async () => {
    const user = userEvent.setup();
    vi.mocked(api.startWorkflowRun).mockResolvedValue({ run_id: "run_7", status: "queued", mode: "inline" });
    vi.mocked(api.getWorkflowRun).mockResolvedValue({
      id: "run_7",
      workflow: "invoice-intake",
      status: "succeeded",
      trigger: "manual",
      input: {},
      created_at: "2026-01-05T10:00:00Z",
      finished_at: "2026-01-05T10:00:03Z",
      steps: [
        {
          id: "parse",
          status: "succeeded",
          output: { text: "ACME invoice 42" },
          started_at: "2026-01-05T10:00:00Z",
          finished_at: "2026-01-05T10:00:01Z",
        },
        { id: "extract", status: "succeeded", output: { data: { total: 42 } } },
      ],
    });
    await openSaved(user);

    await user.click(screen.getByRole("button", { name: "Test" }));
    const dialog = await screen.findByRole("dialog", { name: "Test this workflow" });
    expect(
      within(dialog).getByText(/notify will not be executed, because they write outside the platform/),
    ).toBeInTheDocument();
    const file = new File(["%PDF-1.4"], "invoice.pdf", { type: "application/pdf" });
    await user.upload(within(dialog).getByLabelText(/^document/), file);
    await within(dialog).findByText("invoice.pdf");
    await user.click(within(dialog).getByRole("button", { name: "Start test" }));

    await waitFor(() => expect(api.startWorkflowRun).toHaveBeenCalledTimes(1));
    const [name, body] = vi.mocked(api.startWorkflowRun).mock.calls[0];
    expect(name).toBe("invoice-intake");
    expect(body?.dry_run).toBe(true);
    expect(body?.input).toEqual({
      document: { filename: "invoice.pdf", content_b64: btoa("%PDF-1.4") },
    });
    // The step that writes outside the platform is not sent at all.
    expect((body?.spec as { steps: { id: string }[] }).steps.map((s) => s.id)).toEqual([
      "parse",
      "extract",
    ]);

    await waitFor(() =>
      expect(within(screen.getByTestId("step-parse")).getByText("Succeeded")).toBeInTheDocument(),
    );
    expect(within(screen.getByTestId("step-notify")).getByText("Simulated")).toBeInTheDocument();
    expect(screen.getByText("Dry run: external writes simulated")).toBeInTheDocument();

    // Clicking a row shows that step's output in the inspector's Run tab.
    await user.click(screen.getByTestId("run-row-extract"));
    const inspector = screen.getByRole("complementary", { name: "Inspector" });
    expect(await within(inspector).findByText(/"total": 42/)).toBeInTheDocument();
  });

  it("says so when no executor is mounted, and keeps Run for the saved version", async () => {
    const user = userEvent.setup();
    vi.mocked(api.startWorkflowRun).mockRejectedValue(new ApiUnavailable(404));
    await openSaved(user);

    await user.click(screen.getByRole("button", { name: "Run" }));
    const dialog = await screen.findByRole("dialog", { name: "Run this workflow" });
    await user.upload(within(dialog).getByLabelText(/^document/), new File(["x"], "a.pdf"));
    await within(dialog).findByText("a.pdf");
    await user.click(within(dialog).getByRole("button", { name: "Start run" }));
    expect(
      await screen.findByText("The workflow executor is not available yet on this server."),
    ).toBeInTheDocument();
    expect(vi.mocked(api.startWorkflowRun).mock.calls[0][1]).toEqual({
      input: { document: { filename: "a.pdf", content_b64: btoa("x") } },
    });
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

    await user.click(screen.getByRole("button", { name: "Add step: Chunk text" }));
    expect(within(screen.getByRole("banner")).getByRole("button", { name: "Run" })).toBeDisabled();
  });

  it("offers to restore changes that were not saved", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(
      "adbi.workflow-draft:invoice-intake",
      JSON.stringify({
        baseVersion: 3,
        savedAt: "2026-01-05T08:00:00Z",
        spec: {
          ...SAVED,
          steps: [...SAVED.steps, { id: "mask", kind: "anonymize", params: {}, needs: ["extract"] }],
        },
      }),
    );
    await openSaved(user);

    expect(screen.queryByTestId("step-mask")).toBeNull();
    await user.click(await screen.findByRole("button", { name: "Restore" }));
    expect(await screen.findByTestId("step-mask")).toBeInTheDocument();
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument();
  });

  it("starts from a built-in template and keeps the JSON view editable", async () => {
    const user = userEvent.setup();
    renderBuilder();

    const fromTemplate = await screen.findByRole("button", { name: "Start from a template" });
    await waitFor(() => expect(fromTemplate).toBeEnabled());
    await user.click(fromTemplate);
    const gallery = await screen.findByRole("dialog", { name: "Start from a template" });
    const card = within(gallery).getByText("Index a document").closest("li")!;
    await user.click(within(card).getByRole("button", { name: "Use template" }));
    expect(await screen.findByTestId("step-embed")).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "JSON" }));
    const area = screen.getByLabelText("Workflow JSON") as HTMLTextAreaElement;
    expect(JSON.parse(area.value).steps.map((s: { id: string }) => s.id)).toEqual([
      "parse",
      "chunk",
      "embed",
    ]);
    fireEvent.change(area, {
      target: {
        value: JSON.stringify({
          name: "index-document",
          steps: [{ id: "only", kind: "parse", params: {} }],
        }),
      },
    });
    await user.click(screen.getByRole("button", { name: "Apply to canvas" }));
    expect(await screen.findByTestId("step-only")).toBeInTheDocument();
    expect(screen.queryByTestId("step-embed")).toBeNull();

    await user.click(screen.getByRole("tab", { name: "Text" }));
    expect(screen.getByText(/only: parse\(\)/)).toBeInTheDocument();
  });
});
