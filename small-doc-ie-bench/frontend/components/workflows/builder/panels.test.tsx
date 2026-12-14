import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import type { BuilderRun } from "@/lib/api/workflows";
import { ProblemsPanel, RunPanel } from "./BottomDock";
import {
  START,
  fromSpec,
  planRun,
  runOverlay,
  validateDoc,
  type BuilderDoc,
  type BuilderStep,
} from "./graph";
import { Inspector, type InspectorTab } from "./Inspector";
import { Palette, QuickAdd } from "./Palette";
import { StepCard } from "./StepCard";
import { TEST_CATALOG } from "./testing";
import { WorkflowGraphPreview } from "./WorkflowGraphPreview";

const step = (id: string, kind: BuilderStep["kind"], needs: string[], params = {}): BuilderStep => ({
  id,
  kind,
  params,
  needs,
  when: "",
});

const DOC: BuilderDoc = {
  name: "contract-review",
  description: "",
  enabled: true,
  inputs: [{ name: "document", type: "file" }],
  notes: [],
  positions: {},
  autoLayout: true,
  steps: [
    step("parse", "parse", [], { document: "{{input.document}}" }),
    step("mask", "anonymize", ["parse"], { input: "{{steps.parse.output}}" }),
    step("summary", "chat", ["parse"], { model: "lfm2.5-350m", prompt: "Summarise: " }),
    step("notify", "http", ["summary"], { url: "https://example.test/hook" }),
  ],
};

function InspectorHarness({
  initial = DOC,
  selected,
  onDoc,
}: {
  initial?: BuilderDoc;
  selected: string | null;
  onDoc?: (doc: BuilderDoc) => void;
}) {
  const [doc, setDoc] = useState(initial);
  const [tab, setTab] = useState<InspectorTab>("settings");
  return (
    <Inspector
      doc={doc}
      catalog={TEST_CATALOG}
      selectedId={selected}
      problems={validateDoc(doc, TEST_CATALOG)}
      pickers={{ model: ["lfm2.5-350m", "nuextract3"], schema: ["invoice"] }}
      tab={tab}
      onTab={setTab}
      hasRun={false}
      commit={(next) => {
        setDoc(next);
        onDoc?.(next);
      }}
      onDelete={vi.fn()}
      onDuplicate={vi.fn()}
    />
  );
}

describe("Palette", () => {
  it("groups steps by product, filters them and adds one on click", async () => {
    const user = userEvent.setup();
    const onAdd = vi.fn();
    render(<Palette catalog={TEST_CATALOG} onAdd={onAdd} onSelectStart={vi.fn()} onAddNote={vi.fn()} />);

    for (const group of ["Trigger", "Documents", "Security", "Models", "Logic", "Output"]) {
      expect(screen.getByText(group)).toBeInTheDocument();
    }
    await user.click(screen.getByRole("button", { name: "Add step: Parse document" }));
    expect(onAdd).toHaveBeenCalledWith("parse");

    await user.type(screen.getByLabelText("Search steps"), "webhook");
    expect(screen.getByRole("button", { name: "Add step: HTTP request" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add step: Parse document" })).toBeNull();
  });

  it("carries the step kind when dragged", () => {
    render(<Palette catalog={TEST_CATALOG} onAdd={vi.fn()} onSelectStart={vi.fn()} onAddNote={vi.fn()} />);
    const setData = vi.fn();
    fireEvent.dragStart(screen.getByRole("button", { name: "Add step: Chunk text" }), {
      dataTransfer: { setData, effectAllowed: "" },
    });
    expect(setData).toHaveBeenCalledWith("application/x-adbi-workflow-step", "chunk");
  });

  it("offers the same steps in the quick-add menu and picks the first match on Enter", async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    render(<QuickAdd catalog={TEST_CATALOG} at={{ x: 10, y: 10 }} onPick={onPick} onClose={vi.fn()} />);
    await user.type(screen.getByLabelText("Search steps"), "anonym{Enter}");
    expect(onPick).toHaveBeenCalledWith("anonymize");
  });
});

describe("Inspector", () => {
  it("renders a control per param and writes edits back to the step", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<InspectorHarness selected="mask" onDoc={onDoc} />);

    await user.selectOptions(screen.getByLabelText("operators"), "mask");
    await user.click(screen.getByLabelText(/reversible/));
    const last: BuilderDoc = onDoc.mock.calls.at(-1)![0];
    expect(last.steps.find((s) => s.id === "mask")!.params).toMatchObject({
      operators: "mask",
      reversible: true,
    });
  });

  it("offers model deployments on a model param", () => {
    render(<InspectorHarness selected="summary" />);
    const input = screen.getByLabelText(/^model/);
    const list = document.getElementById(input.getAttribute("list")!)!;
    expect([...list.querySelectorAll("option")].map((o) => o.value)).toEqual([
      "lfm2.5-350m",
      "nuextract3",
    ]);
  });

  it("inserts an upstream variable at the caret", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<InspectorHarness selected="summary" onDoc={onDoc} />);

    const prompt = screen.getByLabelText(/^prompt/) as HTMLTextAreaElement;
    await user.click(prompt);
    const field = prompt.closest("div")!;
    await user.click(within(field).getByRole("button", { name: "Insert variable" }));
    const picker = screen.getByRole("dialog", { name: "Insert variable" });
    // Only what runs before this step is offered: the parallel "mask" branch is not.
    expect(within(picker).queryByText(/steps\.mask/)).toBeNull();
    await user.click(within(picker).getByText("{{steps.parse.output.text}}"));

    expect(prompt).toHaveValue("Summarise: {{steps.parse.output.text}}");
    const last: BuilderDoc = onDoc.mock.calls.at(-1)![0];
    expect(last.steps.find((s) => s.id === "summary")!.params.prompt).toBe(
      "Summarise: {{steps.parse.output.text}}",
    );
  });

  it("flags a reference to a step that does not run before", async () => {
    const user = userEvent.setup();
    render(<InspectorHarness selected="summary" />);
    const prompt = screen.getByLabelText(/^prompt/);
    await user.click(prompt);
    await user.paste("{{steps.mask.output.text}}");
    expect(
      screen.getAllByText(
        "“mask” does not run before this step. Add it under “Runs after” to read it.",
      ).length,
    ).toBeGreaterThan(0);
  });

  it("edits dependencies from “Runs after” and refuses a loop", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<InspectorHarness selected="parse" onDoc={onDoc} />);
    const runsAfter = screen.getByRole("group", { name: "Runs after" });
    // Every other step already waits for parse: choosing one would close a loop.
    expect(within(runsAfter).getByLabelText(/^notify/)).toBeDisabled();
    expect(within(runsAfter).getByLabelText(/^mask/)).toBeDisabled();
  });

  it("adds a merge dependency and a condition", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<InspectorHarness selected="notify" onDoc={onDoc} />);
    await user.click(within(screen.getByRole("group", { name: "Runs after" })).getByLabelText(/^mask/));
    expect(onDoc.mock.calls.at(-1)![0].steps.find((s: BuilderStep) => s.id === "notify").needs).toEqual([
      "summary",
      "mask",
    ]);
    const condition = screen.getByLabelText("Only if…");
    await user.click(condition);
    await user.paste("{{steps.mask.output.text}}");
    expect(onDoc.mock.calls.at(-1)![0].steps.find((s: BuilderStep) => s.id === "notify").when).toBe(
      "{{steps.mask.output.text}}",
    );
    expect(screen.getAllByText("Writes outside the platform").length).toBeGreaterThan(0);
  });

  it("declares typed workflow inputs on Start", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<InspectorHarness selected={START} onDoc={onDoc} />);
    await user.click(screen.getByRole("button", { name: "Add input" }));
    await user.selectOptions(screen.getAllByLabelText("Input type")[1], "number");
    expect(onDoc.mock.calls.at(-1)![0].inputs).toEqual([
      { name: "document", type: "file" },
      { name: "field", type: "number" },
    ]);
  });
});

describe("ProblemsPanel", () => {
  it("lists problems and focuses the step of the one clicked", async () => {
    const user = userEvent.setup();
    const broken: BuilderDoc = {
      ...DOC,
      steps: [...DOC.steps, step("extract", "extract", ["ghost"], { schema: "invoice" })],
    };
    const problems = validateDoc(broken, TEST_CATALOG);
    const onFocus = vi.fn();
    render(<ProblemsPanel problems={problems} onFocus={onFocus} />);

    await user.click(screen.getByText("“extract” needs a value for “model”."));
    expect(onFocus).toHaveBeenCalledWith(
      expect.objectContaining({ code: "missing_param", nodeId: "extract", field: "model" }),
    );
    expect(screen.getByText("“extract” runs after “ghost”, which does not exist.")).toBeInTheDocument();
  });

  it("says so when there is nothing to fix", () => {
    render(<ProblemsPanel problems={[]} onFocus={vi.fn()} />);
    expect(screen.getByText("No problems: this workflow can be saved and run.")).toBeInTheDocument();
  });
});

describe("run status", () => {
  const run: BuilderRun = {
    id: "run_42",
    workflow: "contract-review",
    status: "failed",
    trigger: "manual",
    input: {},
    created_at: "2026-01-05T10:00:00Z",
    finished_at: "2026-01-05T10:00:04Z",
    steps: [
      {
        id: "parse",
        status: "succeeded",
        output: { text: "hello" },
        started_at: "2026-01-05T10:00:00Z",
        finished_at: "2026-01-05T10:00:01.200Z",
      },
      { id: "mask", status: "failed", error: "anonymizer unavailable" },
    ],
  };

  it("shows each step's status, duration and why a step did not run", async () => {
    const user = userEvent.setup();
    const plan = planRun(DOC, TEST_CATALOG, true);
    const overlay = runOverlay(DOC, run, plan);
    const onPick = vi.fn();
    render(<RunPanel doc={DOC} run={run} overlay={overlay} dryRun onPick={onPick} />);

    expect(screen.getByText("Total: 4.0 s")).toBeInTheDocument();
    const parse = screen.getByTestId("run-row-parse");
    expect(within(parse).getByText("Succeeded")).toBeInTheDocument();
    expect(within(parse).getByText("1.2 s")).toBeInTheDocument();
    expect(within(screen.getByTestId("run-row-mask")).getByText("anonymizer unavailable")).toBeInTheDocument();
    expect(within(screen.getByTestId("run-row-summary")).getByText("Skipped: an earlier step failed.")).toBeInTheDocument();
    expect(within(screen.getByTestId("run-row-notify")).getByText("Simulated")).toBeInTheDocument();
    await user.click(parse);
    expect(onPick).toHaveBeenCalledWith("parse");
  });

  it("puts the run status and the markers on the node", () => {
    const overlay = runOverlay(DOC, run);
    render(
      <StepCard
        step={DOC.steps[3]}
        info={TEST_CATALOG.find((c) => c.kind === "http")}
        errorCount={2}
        run={overlay.notify}
      />,
    );
    const card = screen.getByTestId("step-notify");
    expect(within(card).getByText("Notify")).toBeInTheDocument();
    expect(within(card).getByText("HTTP request")).toBeInTheDocument();
    expect(within(card).getByText("Skipped").parentElement).toHaveAttribute("data-status", "skipped");
    expect(within(card).getByLabelText("Writes outside the platform")).toBeInTheDocument();
    expect(within(card).getByLabelText("2 problems")).toBeInTheDocument();
    expect(card.title).toContain("url: https://example.test/hook");
    // A step the run did not reach recedes.
    expect(card).toHaveAttribute("data-dimmed", "true");
  });
});

describe("WorkflowGraphPreview", () => {
  it("draws a saved linear spec top-down with run statuses", () => {
    const doc = fromSpec({
      steps: [
        { id: "parse", kind: "parse", params: {} },
        { id: "extract", kind: "extract", params: {} },
      ],
    });
    expect(doc.steps[1].needs).toEqual(["parse"]);
    render(
      <WorkflowGraphPreview
        steps={[
          { id: "parse", kind: "parse" },
          { id: "extract", kind: "extract" },
        ]}
        statuses={{ parse: "succeeded" }}
      />,
    );
    const graph = screen.getByRole("img", { name: "Workflow graph: parse, extract" });
    const [first, second] = ["parse", "extract"].map(
      (id) => within(graph).getByText(id).parentElement as HTMLElement,
    );
    expect(parseInt(first.style.top)).toBeLessThan(parseInt(second.style.top));
    expect(first.title).toBe("parse · Succeeded");
  });
});

describe("StepCard rename", () => {
  it("renames on double-click, once, and cancels on Escape", async () => {
    const user = userEvent.setup();
    const onRename = vi.fn();
    render(<StepCard step={DOC.steps[0]} info={TEST_CATALOG[0]} onRename={onRename} />);

    await user.dblClick(screen.getByText("Parse"));
    const input = screen.getByLabelText("Step name");
    await user.clear(input);
    await user.type(input, "Read the document{Enter}");
    expect(onRename).toHaveBeenCalledTimes(1);
    // The editor keeps what was typed as the label and derives the id from it.
    expect(onRename).toHaveBeenCalledWith("Read the document");
    expect(screen.queryByLabelText("Step name")).toBeNull();

    await user.dblClick(screen.getByText("Parse"));
    await user.type(screen.getByLabelText("Step name"), "x{Escape}");
    expect(onRename).toHaveBeenCalledTimes(1);
  });
});
