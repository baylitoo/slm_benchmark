import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { AssistantEvent, AssistantSpec } from "@/lib/api/workflow_assistant";
import { AssistantPanel, choiceKey, parseKey } from "./AssistantPanel";
import { TEST_CATALOG } from "./testing";

const api = vi.hoisted(() => ({
  listAssistantModels: vi.fn(),
  streamWorkflowAssistant: vi.fn(),
}));

vi.mock("@/lib/api/workflow_assistant", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api/workflow_assistant")>()),
  ...api,
}));

const PROPOSED: AssistantSpec = {
  name: "invoice-approval",
  description: "",
  steps: [
    { id: "parse", kind: "parse", params: { document: "{{input.file}}" }, needs: [] },
    { id: "extract", kind: "extract", params: { input: "{{steps.parse.output}}" }, needs: ["parse"] },
  ],
};

describe("AssistantPanel", () => {
  beforeEach(() => {
    api.listAssistantModels.mockResolvedValue({
      local: [
        {
          source: "local", deployment: "lfm3-1.7b", model: "LFM3-1.7B-Q4_K_M.gguf", family: "lfm3",
          params_b: 1.7, context_length: 8192, constrained: true, recommended: true,
        },
      ],
      frontier: [{ source: "frontier", upstream: "claude", kind: "anthropic", model: "claude-sonnet-5-5" }],
      default: { source: "local", deployment: "lfm3-1.7b" },
      default_error: null,
    });
  });

  it("renders the streamed proposal and applies it", async () => {
    let release: () => void = () => {};
    api.streamWorkflowAssistant.mockImplementation(
      async (_body: unknown, onEvent: (event: AssistantEvent) => void) => {
        onEvent({ type: "status", phase: "thinking" });
        onEvent({ type: "status", phase: "repairing", attempt: 1, max: 3 });
        await new Promise<void>((resolve) => {
          release = resolve;
        });
        onEvent({
          type: "spec", spec: PROPOSED, valid: true, complete: false, fixes: [],
          changes: { added: ["parse", "extract"], removed: [], changed: [] },
          prefilled: [{ step: "extract", param: "model", value: "nuextract3", reason: "x" }],
        });
        onEvent({
          type: "explanation", text: "Parses the invoice and extracts its fields.", steps: [],
          todo: [{ step: "extract", param: "schema", picker: "schema", help: "Schema name.", message: "is required" }],
        });
        onEvent({ type: "problems", problems: [] });
        onEvent({
          type: "usage", model: "lfm3-1.7b", source: "local", constrained: true, attempts: 2,
          valid_first_try: false, final_valid: true, complete: false, latency_ms: 4200,
          prompt_tokens: 900, completion_tokens: 200,
        });
        onEvent({ type: "done" });
      },
    );
    const onApply = vi.fn();
    const onPreview = vi.fn();
    render(<AssistantPanel spec={null} catalog={TEST_CATALOG} onApply={onApply} onPreview={onPreview} />);

    const select = await screen.findByLabelText("Assistant model");
    await waitFor(() => expect((select as HTMLSelectElement).value).toBe("local:lfm3-1.7b"));
    await userEvent.type(screen.getByLabelText("Describe the workflow"), "Parse an invoice{enter}");

    expect(await screen.findByText("Repairing (1/3)…")).toBeTruthy();
    release();
    expect(await screen.findByText("Parses the invoice and extracts its fields.")).toBeTruthy();
    expect(screen.getByText("2 added")).toBeTruthy();
    expect(screen.getByText("extract.schema")).toBeTruthy();
    expect(screen.getByText("Filled in for you")).toBeTruthy();
    expect(screen.getByText("nuextract3")).toBeTruthy();
    expect(screen.queryByText("Repairing (1/3)…")).toBeNull();
    const body = api.streamWorkflowAssistant.mock.calls[0][0];
    expect(body.model).toEqual({ source: "local", deployment: "lfm3-1.7b" });
    expect(body.messages).toEqual([{ role: "user", content: "Parse an invoice" }]);

    await userEvent.click(screen.getByRole("button", { name: /Preview on canvas/ }));
    expect(onPreview).toHaveBeenLastCalledWith(PROPOSED);
    await userEvent.click(screen.getByRole("button", { name: /Apply/ }));
    expect(onApply).toHaveBeenCalledWith(PROPOSED);
    expect(onPreview).toHaveBeenLastCalledWith(null);
    expect(screen.getByText("Applied")).toBeTruthy();
  });

  it("links a refusal to the page that fixes it", async () => {
    const { AssistantRefusal } = await import("@/lib/api/workflow_assistant");
    api.streamWorkflowAssistant.mockRejectedValue(
      new AssistantRefusal(409, "No local chat model is deployed.", "no_local_model", "catalog"),
    );
    render(<AssistantPanel spec={null} catalog={TEST_CATALOG} onApply={vi.fn()} onPreview={vi.fn()} />);
    await waitFor(() =>
      expect((screen.getByLabelText("Assistant model") as HTMLSelectElement).value).toBe("local:lfm3-1.7b"),
    );
    await userEvent.click(screen.getByText("Parse a supplier invoice and extract its fields"));
    const link = await screen.findByRole("link", { name: /Open the Catalog/ });
    expect(link.getAttribute("href")).toBe("/deploy/catalog");
  });

  it("keeps colons in model ids through the picker value", () => {
    const frontier = { source: "frontier" as const, upstream: "compatible", model: "qwen3:8b" };
    expect(parseKey(choiceKey(frontier))).toEqual(frontier);
    const local = { source: "local" as const, deployment: "lfm3:1.7b" };
    expect(parseKey(choiceKey(local))).toEqual(local);
  });
});
