import { describe, expect, it } from "vitest";
import type { BuilderRun, StepKindInfo, WorkflowDefinitionInput } from "@/lib/api/workflows";
import {
  EMPTY_DOC,
  START,
  addStep,
  ancestors,
  badStepRefs,
  connect,
  cycleMembers,
  disconnect,
  edgesOf,
  fromSpec,
  insertAt,
  layoutGraph,
  parseSpecJson,
  pasteSteps,
  planRun,
  planStepTest,
  removeSteps,
  renameStep,
  renderTemplates,
  runOverlay,
  toCompactText,
  toSpec,
  topoOrder,
  validateDoc,
  variableOptions,
  withProposal,
  wouldCreateCycle,
  type BuilderDoc,
  type BuilderStep,
} from "./graph";
import { TEST_CATALOG } from "./testing";

const CATALOG: StepKindInfo[] = TEST_CATALOG;

const LINEAR: WorkflowDefinitionInput = {
  name: "invoice-intake",
  description: "Parse, extract, anonymize",
  enabled: true,
  steps: [
    { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
    {
      id: "extract",
      kind: "extract",
      params: { schema: "invoice", model: "nuextract3", input: "{{steps.parse.output}}" },
    },
    { id: "anonymize", kind: "anonymize", params: { input: "{{steps.extract.output}}" } },
  ],
};

function step(id: string, needs: string[], extra: Partial<BuilderStep> = {}): BuilderStep {
  return { id, kind: "chunk", params: {}, needs, when: "", ...extra };
}

function docOf(steps: BuilderStep[], extra: Partial<BuilderDoc> = {}): BuilderDoc {
  return {
    name: "demo",
    description: "",
    enabled: true,
    steps,
    inputs: [{ name: "document", type: "file" }],
    notes: [],
    positions: {},
    autoLayout: true,
    ...extra,
  };
}

/** parse -> (left, right) -> merge, plus parse -> merge directly. */
const DIAMOND = docOf([
  step("parse", [], { kind: "parse" }),
  step("left", ["parse"]),
  step("right", ["parse"]),
  step("merge", ["left", "right"]),
]);

describe("spec conversion", () => {
  it("imports a linear spec as a chain and writes needs explicitly", () => {
    const doc = fromSpec(LINEAR);
    expect(doc.steps.map((s) => s.needs)).toEqual([[], ["parse"], ["extract"]]);
    expect(doc.inputs).toEqual([{ name: "document", type: "file" }]);
    expect(doc.autoLayout).toBe(true);

    const spec = toSpec(doc);
    expect(spec.steps.map((s) => [s.id, s.needs])).toEqual([
      ["parse", []],
      ["extract", ["parse"]],
      ["anonymize", ["extract"]],
    ]);
    expect(spec.steps.map((s) => s.params)).toEqual(LINEAR.steps.map((s) => s.params));
  });

  it("round-trips a graph with conditions, notes, inputs and manual positions", () => {
    const doc = docOf(
      [
        step("parse", [], { kind: "parse" }),
        step("left", ["parse"], { when: "{{input.deep}}" }),
        step("merge", ["left", "parse"]),
      ],
      {
        inputs: [
          { name: "document", type: "file", required: true },
          { name: "deep", type: "boolean", description: "Run the long branch" },
        ],
        notes: [{ id: "note_1", text: "check totals", x: 10, y: 20, w: 200, h: 120 }],
        positions: { left: { x: 400, y: 48 } },
        autoLayout: false,
      },
    );
    expect(fromSpec(toSpec(doc))).toEqual(doc);
    expect(toSpec(fromSpec(toSpec(doc)))).toEqual(toSpec(doc));
  });

  it("saves steps in dependency order whatever order they were added in", () => {
    const doc = docOf([step("merge", ["left", "right"]), step("right", []), step("left", ["right"])]);
    expect(toSpec(doc).steps.map((s) => s.id)).toEqual(["right", "left", "merge"]);
    // Re-importing the reordered spec yields the same edges.
    expect(edgesOf(fromSpec(toSpec(doc)).steps).map((e) => e.id).sort()).toEqual(
      edgesOf(doc.steps).map((e) => e.id).sort(),
    );
  });

  it("drops empty params and blank conditions on save", () => {
    const doc = docOf([step("a", [], { params: { size: 512, input: "", x: null }, when: "  " })]);
    expect(toSpec(doc).steps[0]).toEqual({ id: "a", kind: "chunk", params: { size: 512 }, needs: [] });
  });

  it("rejects JSON that is not a workflow, with a reason", () => {
    expect(parseSpecJson("{").error).toBe("This is not valid JSON.");
    expect(parseSpecJson('{"name":"x"}').error).toBe("A workflow needs a “steps” list.");
    expect(parseSpecJson('{"steps":[null]}').error).toBe(
      "Every step needs a string id and a string kind.",
    );
    expect(parseSpecJson(JSON.stringify(LINEAR)).doc?.steps).toHaveLength(3);
  });
});

describe("assistant proposals", () => {
  const proposal: Partial<WorkflowDefinitionInput> = {
    name: "invoices",
    steps: [{ id: "parse", kind: "parse", params: { document: "{{input.file}}" } }],
  };

  it("gives a new workflow the inputs its proposed steps read", () => {
    const spec = withProposal(toSpec({ ...EMPTY_DOC, name: "invoices" }), proposal);
    expect(fromSpec(spec).inputs).toEqual([{ name: "file", type: "file" }]);
  });

  it("keeps an existing workflow's inputs and adds the missing ones", () => {
    const current = toSpec(fromSpec(LINEAR));
    const inputs = fromSpec(withProposal(current, proposal)).inputs.map((f) => f.name);
    expect(inputs).toEqual([...fromSpec(LINEAR).inputs.map((f) => f.name), "file"]);
  });
});

describe("graph queries", () => {
  it("lists ancestors transitively and excludes parallel branches", () => {
    expect([...ancestors(DIAMOND.steps, "merge")].sort()).toEqual(["left", "parse", "right"]);
    expect([...ancestors(DIAMOND.steps, "left")]).toEqual(["parse"]);
    expect(ancestors(DIAMOND.steps, "parse").size).toBe(0);
  });

  it("detects the members of a cycle and what is stuck behind it", () => {
    const steps = [step("a", ["c"]), step("b", ["a"]), step("c", ["b"]), step("d", ["c"]), step("ok", [])];
    expect([...cycleMembers(steps)].sort()).toEqual(["a", "b", "c"]);
    expect(topoOrder(steps)).toEqual({ order: ["ok"], cyclic: ["a", "b", "c", "d"] });
    expect(cycleMembers(DIAMOND.steps).size).toBe(0);
  });

  it("knows which connections would close a loop", () => {
    expect(wouldCreateCycle(DIAMOND.steps, "merge", "parse")).toBe(true);
    expect(wouldCreateCycle(DIAMOND.steps, "left", "left")).toBe(true);
    expect(wouldCreateCycle(DIAMOND.steps, "left", "right")).toBe(false);
    expect(connect(DIAMOND, "merge", "parse")).toBe(DIAMOND);
    expect(connect(DIAMOND, "left", "right").steps[2].needs).toEqual(["parse", "left"]);
  });

  it("derives Start edges for roots only", () => {
    expect(edgesOf(DIAMOND.steps).map((e) => e.id)).toEqual([
      `${START}>parse`,
      "parse>left",
      "parse>right",
      "left>merge",
      "right>merge",
    ]);
  });
});

describe("graph edits", () => {
  it("adds a step after a node, wiring its input to that node's output", () => {
    const { doc, id } = addStep(fromSpec(LINEAR), "anonymize", CATALOG, { after: "parse" });
    expect(id).toBe("anonymize_2");
    const added = doc.steps.find((s) => s.id === id)!;
    expect(added.needs).toEqual(["parse"]);
    expect(added.params).toMatchObject({ operators: "replace", input: "{{steps.parse.output}}" });
  });

  it("adds a first step after Start reading the declared file input", () => {
    const { doc } = addStep(docOf([]), "parse", CATALOG, { after: START });
    expect(doc.steps[0]).toMatchObject({ needs: [], params: { document: "{{input.document}}" } });
  });

  it("inserts a step in the middle of an edge", () => {
    const { doc, id } = addStep(DIAMOND, "anonymize", CATALOG, {
      onEdge: { source: "left", target: "merge" },
    });
    expect(doc.steps.find((s) => s.id === id)!.needs).toEqual(["left"]);
    expect(doc.steps.find((s) => s.id === "merge")!.needs).toEqual(["right", id]);

    const first = addStep(DIAMOND, "guardrails", CATALOG, {
      onEdge: { source: START, target: "parse" },
    });
    expect(first.doc.steps.find((s) => s.id === first.id)!.needs).toEqual([]);
    expect(first.doc.steps.find((s) => s.id === "parse")!.needs).toEqual([first.id]);
  });

  it("keeps a dropped position only when the layout is manual", () => {
    const at = { x: 320, y: 64 };
    expect(addStep(DIAMOND, "chunk", CATALOG, { position: at }).doc.positions).toEqual({});
    const manual = { ...DIAMOND, autoLayout: false };
    expect(addStep(manual, "chunk", CATALOG, { position: at }).doc.positions).toEqual({ chunk: at });
  });

  it("reconnects what waited for a removed step", () => {
    const doc = removeSteps(DIAMOND, ["left"]);
    expect(doc.steps.find((s) => s.id === "merge")!.needs).toEqual(["parse", "right"]);
    expect(removeSteps(fromSpec(LINEAR), ["parse"]).steps[0].needs).toEqual([]);
  });

  it("renames a step everywhere it is used", () => {
    const doc = renameStep(
      { ...fromSpec(LINEAR), positions: { parse: { x: 1, y: 2 } } },
      "parse",
      "read",
    );
    expect(doc.steps[1].needs).toEqual(["read"]);
    expect(doc.steps[1].params.input).toBe("{{steps.read.output}}");
    expect(doc.positions).toEqual({ read: { x: 1, y: 2 } });
    // A taken or malformed name changes nothing.
    expect(renameStep(doc, "read", "extract")).toBe(doc);
    expect(renameStep(doc, "read", "Bad Name")).toBe(doc);
  });

  it("pastes copies that keep their internal links and references", () => {
    const source = fromSpec(LINEAR);
    const { doc, ids } = pasteSteps(source, source.steps.slice(1));
    expect(ids).toEqual(["extract_2", "anonymize_2"]);
    const [extract, anonymize] = ids.map((id) => doc.steps.find((s) => s.id === id)!);
    expect(extract.needs).toEqual(["parse"]);
    expect(anonymize.needs).toEqual(["extract_2"]);
    expect(anonymize.params.input).toBe("{{steps.extract_2.output}}");
  });

  it("disconnects a dependency and turns a step into a root from Start", () => {
    expect(disconnect(DIAMOND, "left", "merge").steps[3].needs).toEqual(["right"]);
    expect(connect(DIAMOND, START, "merge").steps[3].needs).toEqual([]);
  });
});

describe("layout", () => {
  it("is deterministic and places steps in columns by depth", () => {
    const a = layoutGraph(DIAMOND.steps);
    const b = layoutGraph(DIAMOND.steps);
    expect(a).toEqual(b);
    expect(a.depth).toEqual({ parse: 0, left: 1, right: 1, merge: 2 });
    expect(a.nodes.left.x).toBe(a.nodes.right.x);
    expect(a.nodes.parse.x).toBeLessThan(a.nodes.left.x);
    expect(a.nodes.left.x).toBeLessThan(a.nodes.merge.x);
    expect(a.start.x).toBeLessThan(a.nodes.parse.x);
    // Nodes of one column never overlap.
    expect(Math.abs(a.nodes.left.y - a.nodes.right.y)).toBeGreaterThanOrEqual(a.nodeH);
  });

  it("gives an edge that skips a level its own lane, clear of the nodes", () => {
    const steps = [step("a", []), step("b", ["a"]), step("c", ["b", "a"])];
    const layout = layoutGraph(steps);
    const route = layout.routes["a>c"];
    expect(route.waypoints).toHaveLength(1);
    const lane = route.waypoints[0];
    // The lane spans the middle column and sits outside node b's box.
    expect(lane.in.x).toBe(layout.nodes.b.x);
    expect(lane.out.x).toBe(layout.nodes.b.x + layout.nodeW);
    const insideB = lane.in.y >= layout.nodes.b.y && lane.in.y <= layout.nodes.b.y + layout.nodeH;
    expect(insideB).toBe(false);
    expect(layout.routes["a>b"]).toBeUndefined();
  });

  it("lays out top-down for the compact preview and survives a cycle", () => {
    const tb = layoutGraph(DIAMOND.steps, { orientation: "TB", noStart: true });
    expect(tb.nodes.parse.y).toBe(0);
    expect(tb.nodes.left.y).toBe(tb.nodes.right.y);
    expect(tb.nodes.merge.y).toBeGreaterThan(tb.nodes.left.y);
    const loop = layoutGraph([step("a", ["b"]), step("b", ["a"])]);
    expect(Object.keys(loop.nodes).sort()).toEqual(["a", "b"]);
  });
});

describe("variables", () => {
  it("offers the inputs and the outputs of upstream steps only", () => {
    const doc = docOf([
      step("parse", [], { kind: "parse" }),
      step("left", ["parse"], { kind: "anonymize" }),
      step("right", ["parse"]),
    ]);
    const values = variableOptions(doc, "right", CATALOG).map((o) => o.value);
    expect(values).toEqual([
      "{{input.document}}",
      "{{steps.parse.output}}",
      "{{steps.parse.output.text}}",
      "{{steps.parse.output.pages}}",
    ]);
  });

  it("flags references to itself, to unknown steps and to steps that do not run before", () => {
    const text = "{{steps.left.output}} {{ steps.ghost.output }} {{steps.right.output}} {{steps.parse.output}}";
    expect(badStepRefs(DIAMOND, "right", text)).toEqual([
      { ref: "left", reason: "not_upstream" },
      { ref: "ghost", reason: "unknown" },
      { ref: "right", reason: "self" },
    ]);
  });

  it("inserts at the caret, replacing the selection", () => {
    expect(insertAt("Summarise: ", "{{steps.parse.output.text}}", 11)).toEqual({
      text: "Summarise: {{steps.parse.output.text}}",
      caret: 38,
    });
    expect(insertAt("a XX b", "{{input.x}}", 2, 4).text).toBe("a {{input.x}} b");
    expect(insertAt("abc", "!", null).text).toBe("abc!");
  });

  it("renders templates like the executor: whole values keep their type", () => {
    const context = { steps: { parse: { output: { text: "hello", pages: [{ n: 1 }] } } } };
    const out = renderTemplates(
      {
        input: "{{steps.parse.output}}",
        prompt: "Say {{steps.parse.output.text}} / {{steps.parse.output.pages.0.n}}",
        doc: "{{input.document}}",
        gone: "{{steps.ghost.output}}",
      },
      context,
    );
    expect(out.value).toEqual({
      input: { text: "hello", pages: [{ n: 1 }] },
      prompt: "Say hello / 1",
      doc: "{{input.document}}",
      gone: "{{steps.ghost.output}}",
    });
    expect(out.missing).toEqual(["steps.ghost.output"]);
  });
});

describe("validation", () => {
  it("accepts a valid graph", () => {
    expect(validateDoc(fromSpec(LINEAR), CATALOG)).toEqual([]);
  });

  it("reports every kind of problem on the step it concerns", () => {
    const doc = docOf(
      [
        step("extract", [], { kind: "extract", params: { schema: "invoice" } }),
        step("a", ["b"]),
        step("b", ["a"]),
        step("stuck", ["a"]),
        step("orphan", ["ghost"]),
        step("left", ["extract"]),
        step("right", ["extract"], {
          params: { input: "{{steps.left.output}} {{steps.nope.output}} {{input.mode}}" },
          when: "{{steps.extract.output",
        }),
        step("right", ["extract"]),
      ],
      { name: "Bad Name", inputs: [{ name: "document", type: "file" }, { name: "document", type: "text" }] },
    );
    const found = validateDoc(doc, CATALOG).map((p) => `${p.level}:${p.code}:${p.nodeId ?? "-"}`);
    expect(found).toEqual(
      expect.arrayContaining([
        "error:name:-",
        `error:input_field:${START}`,
        "error:missing_param:extract",
        "error:cycle:a",
        "error:cycle:b",
        "error:unreachable:stuck",
        "error:unknown_need:orphan",
        "error:unreachable:orphan",
        "error:not_upstream_ref:right",
        "error:unknown_ref:right",
        "warning:undeclared_input:right",
        "error:condition:right",
        "error:duplicate_id:right",
      ]),
    );
    expect(validateDoc(docOf([]), CATALOG).map((p) => p.code)).toEqual(["no_steps"]);
  });
});

describe("runs", () => {
  const WRITES = docOf([
    step("parse", [], { kind: "parse" }),
    step("notify", ["parse"], { kind: "http", params: { url: "https://example.test/hook" } }),
    step("after", ["notify"]),
    step("side", ["parse"], { when: "{{input.deep}}" }),
  ]);

  it("plans a dry run without the steps that write outside the platform", () => {
    const plan = planRun(WRITES, CATALOG, true);
    expect(plan.simulated).toEqual(["notify"]);
    expect(plan.blocked).toEqual(["after"]);
    expect(plan.spec.steps.map((s) => s.id)).toEqual(["parse", "side"]);
    expect(planRun(WRITES, CATALOG, false).spec.steps).toHaveLength(4);
  });

  const run = (patch: Partial<BuilderRun>): BuilderRun => ({
    id: "run_1",
    workflow: "demo",
    status: "running",
    trigger: "manual",
    input: {},
    steps: [],
    created_at: "2026-01-05T10:00:00Z",
    ...patch,
  });

  it("maps a run onto the steps, deriving what the executor does not report", () => {
    const plan = planRun(WRITES, CATALOG, true);
    const done = {
      id: "parse",
      status: "succeeded" as const,
      output: { text: "hi" },
      started_at: "2026-01-05T10:00:00Z",
      finished_at: "2026-01-05T10:00:01.500Z",
    };
    const live = runOverlay(WRITES, run({ steps: [done] }), plan);
    expect(live.parse).toMatchObject({ status: "succeeded", durationMs: 1500 });
    expect(live.side.status).toBe("running");
    expect(live.notify.status).toBe("simulated");
    expect(live.after).toMatchObject({ status: "skipped", reason: "Skipped: it waits for a simulated step." });

    const over = runOverlay(WRITES, run({ status: "succeeded", steps: [done] }), plan);
    expect(over.side.reason).toBe("Skipped: its condition was not met.");

    const failed = runOverlay(
      WRITES,
      run({ status: "failed", steps: [{ id: "parse", status: "failed", error: "boom" }] }),
    );
    expect(failed.parse).toMatchObject({ status: "failed", error: "boom" });
    expect(failed.notify.reason).toBe("Skipped: an earlier step failed.");
  });

  it("builds a one-step test from the last run's outputs", () => {
    const doc = fromSpec(LINEAR);
    const last = { input: { document: "data:..." }, steps: [{ id: "parse", status: "succeeded" as const, output: { text: "hi" } }] };
    const plan = planStepTest(doc, "extract", last)!;
    expect(plan.spec.steps).toEqual([
      {
        id: "extract",
        kind: "extract",
        params: { schema: "invoice", model: "nuextract3", input: { text: "hi" } },
        needs: [],
      },
    ]);
    expect(plan.missing).toEqual([]);
    expect(plan.input).toEqual({ document: "data:..." });
    expect(planStepTest(doc, "anonymize", last)!.missing).toEqual(["steps.extract.output"]);
  });
});

describe("text form", () => {
  it("prints one line per step in run order", () => {
    const doc = docOf([
      step("merge", ["left"], { when: "{{input.deep}}" }),
      step("left", [], { params: { size: 256 } }),
    ]);
    expect(toCompactText(doc)).toBe(
      ["input: document:file", "left: chunk(size=256)", "merge: chunk() <- left  if {{input.deep}}"].join("\n"),
    );
  });
});
