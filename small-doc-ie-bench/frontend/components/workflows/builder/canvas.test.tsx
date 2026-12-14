import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { beforeAll, describe, expect, it, vi } from "vitest";
import type { BuilderRun, WorkflowStepKind } from "@/lib/api/workflows";
import { Canvas } from "./Canvas";
import {
  fromSpec,
  runOverlay,
  toSpec,
  validateDoc,
  type AddStepOptions,
  type BuilderDoc,
  type NodeRunState,
} from "./graph";
import { Inspector, type InspectorTab } from "./Inspector";
import type { TriggerInfo } from "./kinds";
import { TEST_CATALOG, installCanvasStubs } from "./testing";

const DOC = fromSpec({
  name: "onboarding",
  steps: [
    {
      id: "which_plan",
      kind: "condition",
      needs: [],
      params: { branches: [{ name: "Pro", when: "{{input.plan}} == pro" }], default: "Free" },
    },
    {
      id: "create_deal",
      kind: "http",
      needs: ["which_plan"],
      when: "{{steps.which_plan.output.branch}} == Pro",
      params: { url: "https://crm.example.test/deals" },
    },
    {
      id: "welcome",
      kind: "chat",
      needs: ["which_plan"],
      when: "{{steps.which_plan.output.branch}} == Free",
      params: { model: "lfm2.5-350m", prompt: "Welcome" },
    },
    { id: "wait", kind: "delay", needs: ["welcome"], params: { duration: "3d" } },
  ],
  layout: {
    version: 1,
    auto: true,
    inputs: [
      { name: "email", type: "text", example: "li@example.com" },
      { name: "plan", type: "text", example: "Free" },
    ],
    notes: [],
    positions: {},
    labels: { which_plan: "Which plan?", wait: "Wait 3 days" },
  },
});

function renderCanvas(
  props: {
    overlay?: Record<string, NodeRunState> | null;
    trigger?: TriggerInfo;
    onAddStep?: (kind: WorkflowStepKind, options: AddStepOptions) => void;
  } = {},
) {
  return render(
    <div style={{ width: 1200, height: 700 }}>
      <Canvas
        doc={DOC}
        catalog={TEST_CATALOG}
        problems={[]}
        overlay={props.overlay ?? null}
        selection={[]}
        selectedEdge={null}
        onSelect={vi.fn()}
        commit={vi.fn()}
        onAddStep={props.onAddStep ?? vi.fn()}
        onRename={vi.fn()}
        onEditCondition={vi.fn()}
        onUndo={vi.fn()}
        onRedo={vi.fn()}
        canUndo={false}
        canRedo={false}
        trigger={props.trigger}
      />
    </div>,
  );
}

vi.setConfig({ testTimeout: 30_000 });
beforeAll(installCanvasStubs);

describe("canvas nodes", () => {
  it("draws a condition with one row and one output handle per branch", async () => {
    const user = userEvent.setup();
    const onAddStep = vi.fn();
    renderCanvas({ onAddStep });

    const node = await screen.findByTestId("step-which_plan");
    expect(within(node).getByText("Which plan?")).toBeInTheDocument();
    expect(within(node).getByText("Condition")).toBeInTheDocument();
    const rows = [...node.querySelectorAll("li")];
    expect(rows.map((row) => row.textContent)).toEqual(["Pro", "Free"]);
    expect(
      rows.map((row) => row.querySelector(".react-flow__handle")?.getAttribute("data-handleid")),
    ).toEqual(["b:Pro", "b:Free"]);
    expect(rows[0].title).toBe("{{input.plan}} == pro");
    // A condition has no single output: every link leaves from a branch.
    const wrapper = node.parentElement!;
    expect(wrapper.querySelectorAll(".react-flow__handle.source")).toHaveLength(2);
    expect(wrapper.querySelectorAll(".react-flow__handle.target")).toHaveLength(1);

    // "+" on a row adds the step on that branch.
    await user.click(screen.getByLabelText("Add a step on branch Pro of which_plan"));
    await user.click(
      within(screen.getByRole("dialog", { name: "Add a step" })).getByRole("button", {
        name: "Add step: Delay",
      }),
    );
    expect(onAddStep).toHaveBeenCalledWith("delay", {
      after: "which_plan",
      onEdge: undefined,
      branch: "Pro",
    });

    // Plain steps: name over kind, one handle each side.
    const delay = screen.getByTestId("step-wait");
    expect(within(delay).getByText("Wait 3 days")).toBeInTheDocument();
    expect(within(delay).getByText("Delay")).toBeInTheDocument();
    expect(delay.parentElement!.querySelectorAll(".react-flow__handle")).toHaveLength(2);
  });

  it("shows what starts the workflow and a sample of its payload on the trigger", async () => {
    const { unmount } = renderCanvas();
    let start = await screen.findByTestId("node-start");
    expect(start).toHaveAttribute("data-trigger", "manual");
    expect(within(start).getByText("Start")).toBeInTheDocument();
    expect(within(start).getByText("Manual")).toBeInTheDocument();
    expect(within(start).getByTestId("trigger-sample")).toHaveTextContent("li@example.com · Free");
    unmount();

    renderCanvas({ trigger: { kind: "webhook", name: "Form submitted", others: 1 } });
    start = await screen.findByTestId("node-start");
    expect(within(start).getByText("Form submitted")).toBeInTheDocument();
    expect(within(start).getByText("Webhook +1")).toBeInTheDocument();
    expect(start.querySelector(".wf-tile")).toHaveAttribute("data-tone", "orange");
  });

  it("recedes the branch a run did not take and spins the step that runs", async () => {
    const run: BuilderRun = {
      id: "run_9",
      workflow: "onboarding",
      status: "running",
      trigger: "manual",
      input: { plan: "free" },
      created_at: "2026-01-05T10:00:00Z",
      steps: [{ id: "which_plan", status: "succeeded", output: { branch: "Free" } }],
    };
    renderCanvas({ overlay: runOverlay(DOC, run) });

    const status = (id: string) =>
      screen.getByTestId(`step-${id}`).querySelector("[data-status]")!.getAttribute("data-status");
    await screen.findByTestId("step-welcome");
    expect(status("which_plan")).toBe("succeeded");
    expect(status("welcome")).toBe("running");
    expect(screen.getByTestId("step-welcome").querySelector(".wf-spin")).not.toBeNull();
    expect(screen.getByTestId("step-welcome")).not.toHaveAttribute("data-dimmed");
    expect(screen.getByTestId("step-which_plan")).not.toHaveAttribute("data-dimmed");
    // Not taken, and not reached yet: both recede.
    expect(screen.getByTestId("step-create_deal")).toHaveAttribute("data-dimmed", "true");
    // The whole node recedes, handles included.
    expect(screen.getByTestId("step-create_deal").parentElement).toHaveClass("wf-dimmed");
    expect(screen.getByTestId("step-welcome").parentElement).not.toHaveClass("wf-dimmed");
    expect(screen.getByTestId("step-wait")).toHaveAttribute("data-dimmed", "true");
    expect(within(screen.getByTestId("step-create_deal")).getByText("Skipped")).toBeInTheDocument();
  });

  it("keeps the zoom controls in one group, without a minimap", async () => {
    renderCanvas();
    await screen.findByTestId("node-start");
    const zoom = screen.getByRole("toolbar", { name: "Zoom" });
    expect(within(zoom).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual([
      "Zoom in",
      "Zoom out",
      "Fit to view",
    ]);
    expect(document.querySelector(".react-flow__minimap")).toBeNull();
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
  });
});

function Harness({ selected, onDoc }: { selected: string; onDoc: (doc: BuilderDoc) => void }) {
  const [doc, setDoc] = useState(DOC);
  const [tab, setTab] = useState<InspectorTab>("settings");
  return (
    <Inspector
      doc={doc}
      catalog={TEST_CATALOG}
      selectedId={selected}
      problems={validateDoc(doc, TEST_CATALOG)}
      pickers={{}}
      tab={tab}
      onTab={setTab}
      hasRun={false}
      commit={(next) => {
        setDoc(next);
        onDoc(next);
      }}
      onDelete={vi.fn()}
      onDuplicate={vi.fn()}
    />
  );
}

describe("inspector: condition and branches", () => {
  const whens = (doc: BuilderDoc) =>
    Object.fromEntries(toSpec(doc).steps.map((s) => [s.id, s.when]));

  it("edits branch names and expressions, the steps of a branch following its name", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<Harness selected="which_plan" onDoc={onDoc} />);

    const first = screen.getByTestId("branch-editor-0");
    const name = within(first).getByLabelText("Branch name");
    await user.clear(name);
    await user.type(name, "Paid");
    // Nothing moves while the name is being typed.
    expect(onDoc).not.toHaveBeenCalled();
    await user.tab();
    expect(whens(onDoc.mock.calls.at(-1)![0]).create_deal).toBe(
      "{{steps.which_plan.output.branch}} == Paid",
    );

    // The expression takes the variable picker.
    const when = within(first).getByLabelText("When");
    await user.click(when);
    await user.click(within(first).getByRole("button", { name: "Insert variable" }));
    expect(
      within(screen.getByRole("dialog", { name: "Insert variable" })).getByText("{{input.plan}}"),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");

    await user.click(screen.getByRole("button", { name: "Add branch" }));
    const last: BuilderDoc = onDoc.mock.calls.at(-1)![0];
    expect(last.steps[0].params.branches).toEqual([
      { name: "Paid", when: "{{input.plan}} == pro" },
      { name: "branch", when: "" },
    ]);
    expect(screen.getByText("Branch “branch” of “which_plan” needs an expression.")).toBeInTheDocument();

    // Renaming the default branch moves its steps too, and only its own: the
    // name passes through "Paid" on the way without taking that branch's steps.
    const fallback = screen.getByLabelText("Default branch");
    await user.clear(fallback);
    await user.type(fallback, "Paid later{Enter}");
    const renamed = whens(onDoc.mock.calls.at(-1)![0]);
    expect(renamed.welcome).toBe('{{steps.which_plan.output.branch}} == "Paid later"');
    expect(renamed.create_deal).toBe("{{steps.which_plan.output.branch}} == Paid");
  });

  it("shows a step's branch as a choice, not as free text", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<Harness selected="create_deal" onDoc={onDoc} />);

    const branch = screen.getByLabelText("Branch of Which plan?");
    expect(branch).toHaveValue("Pro");
    expect(screen.getByLabelText("Only if…")).toHaveValue("");
    await user.selectOptions(branch, "Free");
    expect(whens(onDoc.mock.calls.at(-1)![0]).create_deal).toBe(
      "{{steps.which_plan.output.branch}} == Free",
    );
    await user.selectOptions(branch, "Any branch");
    expect(whens(onDoc.mock.calls.at(-1)![0]).create_deal).toBeUndefined();
  });

  it("says how long a delay waits and flags one that is not a duration", async () => {
    const user = userEvent.setup();
    const onDoc = vi.fn();
    render(<Harness selected="wait" onDoc={onDoc} />);
    expect(screen.getByText("Waits 3 d.")).toBeInTheDocument();
    const duration = screen.getByLabelText(/^duration/);
    await user.clear(duration);
    await user.type(duration, "soon");
    expect(
      screen.getByText("“wait” needs a duration such as 30s, 15m, 2h or 3d."),
    ).toBeInTheDocument();
  });
});
