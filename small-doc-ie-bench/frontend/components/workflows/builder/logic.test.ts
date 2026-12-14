import { describe, expect, it } from "vitest";
import type { BuilderRun, WorkflowDefinitionInput } from "@/lib/api/workflows";
import {
  NODE_H,
  START,
  addStep,
  branchWhen,
  canvasLayout,
  connect,
  describeWait,
  disconnect,
  durationSeconds,
  edgesOf,
  fromSpec,
  isDimmed,
  parseBranchWhen,
  planStepTest,
  removeSteps,
  renameStep,
  runOverlay,
  setBranches,
  setDefaultBranch,
  setLabel,
  stepHeight,
  stepPath,
  titleOf,
  toSpec,
  triggerSample,
  updateStep,
  validateDoc,
} from "./graph";
import { TEST_CATALOG } from "./testing";

/** webhook -> which_plan -> (Pro: deal + notify in parallel) / (Free: welcome -> wait -> tips). */
const ONBOARDING: WorkflowDefinitionInput = {
  name: "onboarding",
  description: "",
  enabled: true,
  steps: [
    {
      id: "which_plan",
      kind: "condition",
      needs: [],
      params: {
        branches: [{ name: "Pro", when: "{{input.plan}} == pro" }],
        default: "Free",
      },
    },
    {
      id: "deal",
      kind: "http",
      needs: ["which_plan"],
      when: "{{steps.which_plan.output.branch}} == Pro",
      params: { url: "https://crm.example.test/deals" },
    },
    {
      id: "notify",
      kind: "chat",
      needs: ["which_plan"],
      when: '{{steps.which_plan.output.branch}} == "Pro" and ({{input.seats}} > 10)',
      params: { model: "lfm2.5-350m", prompt: "New Pro signup" },
    },
    {
      id: "welcome",
      kind: "chat",
      needs: ["which_plan"],
      when: "{{steps.which_plan.output.branch}} == Free",
      params: { model: "lfm2.5-350m", prompt: "Welcome" },
    },
    { id: "wait", kind: "delay", needs: ["welcome"], params: { duration: "3d" } },
    {
      id: "tips",
      kind: "chat",
      needs: ["wait"],
      params: { model: "lfm2.5-350m", prompt: "Tips after {{steps.welcome.output.text}}" },
    },
  ],
  layout: {
    version: 1,
    auto: true,
    inputs: [
      { name: "email", type: "text", example: "li@example.com" },
      { name: "plan", type: "text", example: "Free" },
      { name: "seats", type: "number" },
    ],
    notes: [],
    positions: {},
    labels: { which_plan: "Which plan?", [START]: "Form submitted" },
  },
};

const step = (doc: ReturnType<typeof fromSpec>, id: string) => doc.steps.find((s) => s.id === id)!;

describe("condition branches", () => {
  it("reads a branch test out of `when` and writes it back unchanged", () => {
    const doc = fromSpec(ONBOARDING);
    expect(step(doc, "deal")).toMatchObject({ branch: { of: "which_plan", name: "Pro" }, when: "" });
    // What follows the branch test stays the step's own condition.
    expect(step(doc, "notify")).toMatchObject({
      branch: { of: "which_plan", name: "Pro" },
      when: "{{input.seats}} > 10",
    });
    expect(step(doc, "tips").branch).toBeUndefined();

    const saved = toSpec(doc);
    const when = Object.fromEntries(saved.steps.map((s) => [s.id, s.when]));
    expect(when).toEqual({
      which_plan: undefined,
      deal: "{{steps.which_plan.output.branch}} == Pro",
      notify: "{{steps.which_plan.output.branch}} == Pro and ({{input.seats}} > 10)",
      welcome: "{{steps.which_plan.output.branch}} == Free",
      wait: undefined,
      tips: undefined,
    });
    expect(toSpec(fromSpec(saved))).toEqual(saved);
    expect(saved.layout).toMatchObject({
      labels: { which_plan: "Which plan?", [START]: "Form submitted" },
      inputs: [{ name: "email", example: "li@example.com" }, { name: "plan" }, { name: "seats" }],
    });
  });

  it("quotes a branch name the condition grammar would misread, and reads it back", () => {
    for (const name of ["Pro", "pro-annual", "Big spender", "not", "2024", "true"]) {
      const when = branchWhen({ of: "plan", name });
      expect(parseBranchWhen(when)).toEqual({ of: "plan", name, rest: "" });
    }
    expect(branchWhen({ of: "plan", name: "Pro" })).toBe("{{steps.plan.output.branch}} == Pro");
    expect(branchWhen({ of: "plan", name: "Big spender" })).toBe(
      '{{steps.plan.output.branch}} == "Big spender"',
    );
    expect(parseBranchWhen("{{steps.plan.output.verdict}} == allow")).toBeNull();
    // A test on something that is not a condition step stays free text.
    const plain = fromSpec({
      steps: [
        { id: "check", kind: "guardrails", params: {} },
        { id: "next", kind: "chunk", params: {}, when: "{{steps.check.output.branch}} == a" },
      ],
    });
    expect(plain.steps[1]).toMatchObject({ when: "{{steps.check.output.branch}} == a" });
    expect(plain.steps[1].branch).toBeUndefined();
  });

  it("draws one edge per link, leaving from the branch row", () => {
    const edges = edgesOf(fromSpec(ONBOARDING).steps);
    expect(edges.map((e) => [e.source, e.target, e.branch])).toEqual([
      [START, "which_plan", undefined],
      ["which_plan", "deal", "Pro"],
      ["which_plan", "notify", "Pro"],
      ["which_plan", "welcome", "Free"],
      ["welcome", "wait", undefined],
      ["wait", "tips", undefined],
    ]);
  });

  it("connects from a branch row, moves a step to another branch, and disconnects", () => {
    let doc = fromSpec(ONBOARDING);
    doc = connect(doc, "which_plan", "tips", "Free");
    expect(step(doc, "tips")).toMatchObject({
      needs: ["wait", "which_plan"],
      branch: { of: "which_plan", name: "Free" },
    });
    doc = connect(doc, "which_plan", "deal", "Free");
    expect(step(doc, "deal").branch).toEqual({ of: "which_plan", name: "Free" });
    expect(toSpec(doc).steps.find((s) => s.id === "deal")!.when).toBe(
      "{{steps.which_plan.output.branch}} == Free",
    );
    doc = disconnect(doc, "which_plan", "deal");
    expect(step(doc, "deal")).toMatchObject({ needs: [], branch: null });
    expect(toSpec(doc).steps.find((s) => s.id === "deal")!.when).toBeUndefined();
    // Unticking the condition under "Runs after" takes the step off its branch too.
    doc = updateStep(doc, "welcome", { needs: [] });
    expect(step(doc, "welcome").branch).toBeNull();
  });

  it("keeps the steps of a branch through renames of the branch and of the condition", () => {
    let doc = fromSpec(ONBOARDING);
    doc = setBranches(doc, "which_plan", [{ name: "Paid", when: "{{input.plan}} == pro" }], {
      Pro: "Paid",
    });
    doc = setDefaultBranch(doc, "which_plan", "Trial");
    doc = renameStep(doc, "which_plan", "plan");
    const when = Object.fromEntries(toSpec(doc).steps.map((s) => [s.id, s.when]));
    expect(when.deal).toBe("{{steps.plan.output.branch}} == Paid");
    expect(when.notify).toBe("{{steps.plan.output.branch}} == Paid and ({{input.seats}} > 10)");
    expect(when.welcome).toBe("{{steps.plan.output.branch}} == Trial");
    expect(titleOf(doc, "plan")).toBe("Which plan?");
    expect(validateDoc(doc, TEST_CATALOG).filter((p) => p.level === "error")).toEqual([]);
  });

  it("keeps the steps of a branch named like an object property when an expression is edited", () => {
    const spec: WorkflowDefinitionInput = {
      name: "routing",
      description: "",
      enabled: true,
      steps: [
        {
          id: "choice",
          kind: "condition",
          needs: [],
          params: { branches: [{ name: "constructor", when: "{{input.kind}} == a" }], default: "toString" },
        },
        {
          id: "build",
          kind: "chunk",
          needs: ["choice"],
          when: "{{steps.choice.output.branch}} == constructor",
          params: {},
        },
        {
          id: "print",
          kind: "chunk",
          needs: ["choice"],
          when: "{{steps.choice.output.branch}} == toString",
          params: {},
        },
      ],
    };
    const edited = setBranches(fromSpec(spec), "choice", [
      { name: "constructor", when: "{{input.kind}} == b" },
    ]);
    const when = Object.fromEntries(toSpec(edited).steps.map((s) => [s.id, s.when]));
    expect(when.build).toBe("{{steps.choice.output.branch}} == constructor");
    expect(when.print).toBe("{{steps.choice.output.branch}} == toString");
  });

  it("adds a step on a branch, never reading a condition's or a delay's output as data", () => {
    let doc = fromSpec({ ...ONBOARDING, steps: ONBOARDING.steps.slice(0, 2) });
    // Nothing chosen: the first branch that has no step yet.
    let added = addStep(doc, "chat", TEST_CATALOG, { after: "which_plan" });
    expect(step(added.doc, added.id).branch).toEqual({ of: "which_plan", name: "Free" });
    added = addStep(doc, "anonymize", TEST_CATALOG, { after: "which_plan", branch: "Pro" });
    expect(step(added.doc, added.id)).toMatchObject({
      needs: ["which_plan"],
      branch: { of: "which_plan", name: "Pro" },
    });
    expect(step(added.doc, added.id).params.input).toBeUndefined();

    // A step dropped on a branch link takes the branch; what was there now follows it.
    added = addStep(doc, "delay", TEST_CATALOG, {
      onEdge: { source: "which_plan", target: "deal" },
    });
    expect(step(added.doc, added.id).branch).toEqual({ of: "which_plan", name: "Pro" });
    expect(step(added.doc, "deal")).toMatchObject({ needs: [added.id], branch: null });

    doc = fromSpec(ONBOARDING);
    added = addStep(doc, "anonymize", TEST_CATALOG, { after: "wait" });
    expect(step(added.doc, added.id).params.input).toBe("{{steps.welcome.output}}");
  });

  it("hands a removed step's place on a branch to what followed it", () => {
    let doc = removeSteps(fromSpec(ONBOARDING), ["welcome"]);
    expect(step(doc, "wait")).toMatchObject({
      needs: ["which_plan"],
      branch: { of: "which_plan", name: "Free" },
    });
    doc = removeSteps(doc, ["which_plan"]);
    expect(doc.steps.every((s) => !s.branch)).toBe(true);
    expect(doc.labels).toEqual({ [START]: "Form submitted" });
  });

  it("reports duplicate, unnamed and empty branches, and a step left on a removed one", () => {
    const base = fromSpec(ONBOARDING);
    const doc = setBranches(base, "which_plan", [
      { name: "Gold", when: "{{input.plan}} == gold" },
      { name: "Gold", when: "" },
      { name: "a/b", when: "pro" },
      { name: "Free", when: "{{input.plan}} == free" },
    ]);
    const messages = validateDoc(doc, TEST_CATALOG)
      .filter((p) => p.code === "branch")
      .map((p) => [p.nodeId, p.message, p.vars?.branch]);
    expect(messages).toEqual([
      ["which_plan", "“{step}” has two branches named “{branch}”.", "Gold"],
      ["which_plan", "Branch “{branch}” of “{step}” needs an expression.", "Gold"],
      [
        "which_plan",
        "A branch of “{step}” needs a name made of letters, digits, spaces, dashes and underscores.",
        "a/b",
      ],
      [
        "which_plan",
        "The expression of branch “{branch}” of “{step}” must reference a value, such as {{input.plan}} == pro.",
        "a/b",
      ],
      ["which_plan", "“{step}” has two branches named “{branch}”.", "Free"],
      ["deal", "“{step}” is on branch “{branch}” of “{condition}”, which no longer exists.", "Pro"],
      ["notify", "“{step}” is on branch “{branch}” of “{condition}”, which no longer exists.", "Pro"],
    ]);
  });
});

describe("delay", () => {
  it("reads durations and says them in words", () => {
    expect(["30s", "15m", "2h", "3d", "1h 30m"].map(durationSeconds)).toEqual([
      30, 900, 7200, 259200, 5400,
    ]);
    expect(["", "soon", "3", "3 weeks", "0s"].map(durationSeconds)).toEqual([
      null,
      null,
      null,
      null,
      null,
    ]);
    expect([259200, 5400, 45].map(describeWait)).toEqual(["3 d", "1 h 30 min", "45 s"]);
  });

  it("flags a duration that is not one, and leaves a templated one to the server", () => {
    const base = fromSpec(ONBOARDING);
    const problems = (duration: string) =>
      validateDoc(updateStep(base, "wait", { params: { duration } }), TEST_CATALOG)
        .filter((p) => p.nodeId === "wait")
        .map((p) => p.code);
    expect(problems("3 weeks")).toEqual(["duration"]);
    expect(problems("")).toEqual(["missing_param"]);
    expect(problems("{{input.wait}}")).toEqual(["undeclared_input"]);
    expect(problems("3d")).toEqual([]);
  });
});

describe("canvas geometry", () => {
  it("makes a condition one row taller per branch and orders targets like its rows", () => {
    const doc = fromSpec(ONBOARDING);
    expect(stepHeight(step(doc, "deal"))).toBe(NODE_H);
    expect(stepHeight(step(doc, "which_plan"))).toBeGreaterThan(NODE_H + 2 * 20);
    const layout = canvasLayout(doc);
    // Pro is the first row: its steps sit above the Free branch's.
    expect(layout.nodes.deal.y).toBeLessThan(layout.nodes.welcome.y);
    expect(layout.nodes.notify.y).toBeLessThan(layout.nodes.welcome.y);
    expect(layout.nodes.which_plan.x).toBeLessThan(layout.nodes.deal.x);
    expect(layout.nodes.welcome.x).toBeLessThan(layout.nodes.wait.x);

    // Swapping the rows swaps the sides.
    const swapped = canvasLayout(
      updateStep(doc, "which_plan", {
        params: { branches: [{ name: "Free", when: "{{input.plan}} == free" }], default: "Pro" },
      }),
    );
    expect(swapped.nodes.welcome.y).toBeLessThan(swapped.nodes.deal.y);
  });

  it("shows example values on the trigger, else the field names", () => {
    const doc = fromSpec(ONBOARDING);
    expect(triggerSample(doc)).toBe("li@example.com · Free");
    expect(triggerSample({ inputs: [{ name: "document", type: "file" }] })).toBe("document");
    expect(titleOf(doc, START)).toBe("Form submitted");
    // A label that says no more than the id is not kept.
    expect(setLabel(doc, "which_plan", "Which plan").labels).toEqual({ [START]: "Form submitted" });
  });

  it("routes an edge at right angles with rounded corners", () => {
    const { d, mid } = stepPath({ x: 0, y: 0 }, { x: 80, y: 60 }, undefined, true);
    expect(d).toBe("M0,0 L32,0 Q40,0 40,8 L40,52 Q40,60 48,60 L80,60");
    expect(mid).toEqual({ x: 40, y: 30 });
    expect(stepPath({ x: 0, y: 10 }, { x: 80, y: 10 }, undefined, true).d).toBe("M0,10 L80,10");
    // Siblings keep apart: the crossing run moves along the flow.
    expect(stepPath({ x: 0, y: 0 }, { x: 80, y: 60 }, undefined, true, { bend: 12 }).d).toContain(
      "L52,52",
    );
    // Top-down for the compact preview, through a lane.
    const tb = stepPath(
      { x: 0, y: 0 },
      { x: 0, y: 200 },
      { waypoints: [{ in: { x: 60, y: 60 }, out: { x: 60, y: 120 } }] },
      false,
    ).d;
    expect(tb.startsWith("M0,0 L0,22")).toBe(true);
    expect(tb.endsWith("L0,200")).toBe(true);
    expect(tb).not.toContain("C");
  });
});

describe("a run with branches", () => {
  const run = (steps: BuilderRun["steps"], status: BuilderRun["status"] = "running"): BuilderRun => ({
    id: "run_1",
    workflow: "onboarding",
    status,
    trigger: "manual",
    input: {},
    steps,
    created_at: "2026-01-05T10:00:00Z",
  });

  it("recedes the branch that was not taken and everything only it leads to", () => {
    const doc = fromSpec(ONBOARDING);
    const taken = { id: "which_plan", status: "succeeded" as const, output: { branch: "Free" } };
    const live = runOverlay(doc, run([taken]));
    expect(live.deal).toMatchObject({ status: "skipped", reason: "Skipped: its branch was not taken." });
    expect(live.notify.status).toBe("skipped");
    expect(live.welcome.status).toBe("running");
    expect(live.wait.status).toBe("queued");
    expect(
      Object.entries(live)
        .filter(([, state]) => isDimmed(state))
        .map(([id]) => id),
    ).toEqual(["deal", "notify", "wait", "tips"]);

    // A delay a dry run did not wait shows as simulated, and what follows it ran.
    const dry = runOverlay(
      doc,
      run(
        [
          taken,
          { id: "welcome", status: "succeeded", output: { text: "hi" } },
          {
            id: "wait",
            status: "succeeded",
            output: { duration: "3d", seconds: 259200, simulated: true },
          },
          { id: "tips", status: "succeeded", output: { text: "tips" } },
        ],
        "succeeded",
      ),
    );
    expect(dry.wait).toMatchObject({ status: "simulated", reason: "Simulated: the test did not wait." });
    expect(dry.tips.status).toBe("succeeded");

    const pro = runOverlay(doc, run([{ ...taken, output: { branch: "Pro" } }], "succeeded"));
    expect(["welcome", "wait", "tips"].map((id) => pro[id].reason)).toEqual([
      "Skipped: its branch was not taken.",
      "Skipped: its branch was not taken.",
      "Skipped: its branch was not taken.",
    ]);
  });

  it("tests a condition alone with its references intact", () => {
    const doc = connect(
      {
        ...fromSpec(ONBOARDING),
        steps: [
          ...fromSpec(ONBOARDING).steps,
          {
            id: "tier",
            kind: "condition",
            needs: ["welcome"],
            when: "",
            params: { branches: [{ name: "long", when: "{{steps.welcome.output.text}} != hi" }] },
          },
        ],
      },
      "welcome",
      "tier",
    );
    const last = {
      input: { plan: "free" },
      steps: [{ id: "welcome", status: "succeeded" as const, output: { text: "hello" } }],
    };
    const plan = planStepTest(doc, "tier", last)!;
    expect(plan.spec.steps[0].params.branches).toEqual([
      { name: "long", when: "{{input._steps.welcome.output.text}} != hi" },
    ]);
    expect(plan.input).toEqual({ plan: "free", _steps: { welcome: { output: { text: "hello" } } } });
    expect(plan.missing).toEqual([]);
  });
});
