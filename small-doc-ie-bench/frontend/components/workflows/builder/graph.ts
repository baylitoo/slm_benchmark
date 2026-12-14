// The Builder's document model and every pure operation on it: conversion
// to and from a WorkflowSpec, graph edits, the layered layout, validation,
// template variables, dry-run planning and run overlays. No React, no I/O.

import type {
  BuilderRun,
  BuilderRunStatus,
  StepKindInfo,
  WorkflowDefinitionInput,
  WorkflowStep,
  WorkflowStepKind,
} from "@/lib/api/workflows";

/** Id of the Start node (the workflow input). Never a step id: step ids start with a letter. */
export const START = "__start__";

export type InputType = "text" | "file" | "number" | "boolean" | "json";
export const INPUT_TYPES: InputType[] = ["text", "file", "number", "boolean", "json"];

export interface InputField {
  name: string;
  type: InputType;
  required?: boolean;
  description?: string;
}

export interface XY {
  x: number;
  y: number;
}

export interface NoteItem {
  id: string;
  text: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface BuilderStep {
  id: string;
  kind: WorkflowStepKind;
  params: Record<string, unknown>;
  /** Always explicit in the editor: [] is a root (runs right after Start). */
  needs: string[];
  /** "" means unconditional. */
  when: string;
}

export interface BuilderDoc {
  name: string;
  description: string;
  enabled: boolean;
  steps: BuilderStep[];
  inputs: InputField[];
  notes: NoteItem[];
  /** Only nodes the user placed by hand; everything else follows the layout. */
  positions: Record<string, XY>;
  autoLayout: boolean;
}

/** What `WorkflowSpec.layout` holds. */
export interface BuilderLayout {
  version: 1;
  auto: boolean;
  inputs: InputField[];
  notes: NoteItem[];
  positions: Record<string, XY>;
}

export const STEP_ID_RE = /^[a-z][a-z0-9_]{0,39}$/;
export const WORKFLOW_NAME_RE = /^[a-z][a-z0-9-]{0,62}$/;
export const INPUT_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
export const RESERVED_NAMES = [
  "connectors",
  "runs",
  "schedules",
  "steps",
  "templates",
  "triggers",
  "validate",
];

export const EMPTY_DOC: BuilderDoc = {
  name: "",
  description: "",
  enabled: true,
  steps: [],
  inputs: [{ name: "document", type: "file", required: true }],
  notes: [],
  positions: {},
  autoLayout: true,
};

// ---------------------------------------------------------------------------
// Spec <-> document
// ---------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isXY(value: unknown): value is XY {
  return isRecord(value) && typeof value.x === "number" && typeof value.y === "number";
}

function parseLayout(raw: unknown): Omit<BuilderLayout, "version"> {
  const layout = isRecord(raw) ? raw : {};
  const inputs: InputField[] = Array.isArray(layout.inputs)
    ? layout.inputs
        .filter((f): f is Record<string, unknown> => isRecord(f) && typeof f.name === "string")
        .map((f) => ({
          name: f.name as string,
          type: INPUT_TYPES.includes(f.type as InputType) ? (f.type as InputType) : "text",
          ...(f.required ? { required: true } : {}),
          ...(typeof f.description === "string" && f.description
            ? { description: f.description }
            : {}),
        }))
    : [];
  const notes: NoteItem[] = Array.isArray(layout.notes)
    ? layout.notes
        .filter((n): n is Record<string, unknown> => isRecord(n) && isXY(n))
        .map((n, i) => ({
          id: typeof n.id === "string" ? n.id : `note_${i + 1}`,
          text: typeof n.text === "string" ? n.text : "",
          x: n.x as number,
          y: n.y as number,
          w: typeof n.w === "number" ? n.w : 200,
          h: typeof n.h === "number" ? n.h : 120,
        }))
    : [];
  const positions: Record<string, XY> = {};
  if (isRecord(layout.positions)) {
    for (const [id, value] of Object.entries(layout.positions)) {
      if (isXY(value)) positions[id] = { x: value.x, y: value.y };
    }
  }
  return { auto: layout.auto !== false, inputs, notes, positions };
}

/** Field names used as `{{input.<name>}}` anywhere in the steps, in first-use order. */
export function referencedInputs(steps: Pick<BuilderStep, "params" | "when">[]): string[] {
  const names: string[] = [];
  for (const step of steps) {
    for (const text of [...collectStrings(step.params), step.when ?? ""]) {
      for (const path of templatePaths(text)) {
        const [root, name] = path.split(".");
        if (root === "input" && name && !name.startsWith("_") && !names.includes(name)) {
          names.push(name);
        }
      }
    }
  }
  return names;
}

/**
 * A saved (or pasted, or model-written) spec as an editor document. A step
 * without `needs` runs after the step listed before it, so a linear spec
 * becomes a chain. A spec without layout gets its inputs inferred from the
 * `{{input.x}}` references it contains.
 */
export function fromSpec(spec: Partial<WorkflowDefinitionInput>): BuilderDoc {
  const steps: BuilderStep[] = [];
  let previous: string | null = null;
  for (const raw of spec.steps ?? []) {
    const needs: string[] = Array.isArray(raw.needs)
      ? raw.needs.filter((n): n is string => typeof n === "string")
      : previous !== null
        ? [previous]
        : [];
    steps.push({
      id: raw.id,
      kind: raw.kind,
      params: isRecord(raw.params) ? { ...raw.params } : {},
      needs: [...new Set(needs)],
      when: typeof raw.when === "string" ? raw.when : "",
    });
    previous = raw.id;
  }
  const layout = parseLayout(spec.layout);
  const ids = new Set(steps.map((s) => s.id));
  const hasLayout = isRecord(spec.layout);
  return {
    name: spec.name ?? "",
    description: spec.description ?? "",
    enabled: spec.enabled ?? true,
    steps,
    inputs: hasLayout
      ? layout.inputs
      : referencedInputs(steps).map((name) => ({
          name,
          type: /doc|file|pdf|image|scan/i.test(name) ? ("file" as const) : ("text" as const),
        })),
    notes: layout.notes,
    positions: Object.fromEntries(
      Object.entries(layout.positions).filter(([id]) => ids.has(id) || id === START),
    ),
    autoLayout: layout.auto,
  };
}

function cleanParams(params: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined),
  );
}

/**
 * The spec to save or run. `needs` is always written explicitly and steps are
 * listed in dependency order, so an executor that runs steps as listed still
 * runs every step after the ones it depends on.
 */
export function toSpec(doc: BuilderDoc): WorkflowDefinitionInput {
  const byId = new Map(doc.steps.map((s) => [s.id, s]));
  const { order, cyclic } = topoOrder(doc.steps);
  const steps: WorkflowStep[] = [...order, ...cyclic].map((id) => {
    const step = byId.get(id)!;
    return {
      id: step.id,
      kind: step.kind,
      params: cleanParams(step.params),
      needs: [...step.needs],
      ...(step.when.trim() ? { when: step.when.trim() } : {}),
    };
  });
  const layout: BuilderLayout = {
    version: 1,
    auto: doc.autoLayout,
    inputs: doc.inputs,
    notes: doc.notes,
    positions: doc.positions,
  };
  return {
    name: doc.name.trim(),
    description: doc.description,
    enabled: doc.enabled,
    steps,
    layout: layout as unknown as Record<string, unknown>,
  };
}

// ---------------------------------------------------------------------------
// Graph queries
// ---------------------------------------------------------------------------

type NeedsOnly = Pick<BuilderStep, "id" | "needs">;

/**
 * Dependency order, stable against the listed order (the first listed step
 * whose dependencies are all placed goes next). Steps blocked by a cycle or by
 * themselves are returned in `cyclic`, in listed order.
 */
export function topoOrder(steps: NeedsOnly[]): { order: string[]; cyclic: string[] } {
  const ids = new Set(steps.map((s) => s.id));
  const placed = new Set<string>();
  const order: string[] = [];
  let progressed = true;
  while (progressed) {
    progressed = false;
    for (const step of steps) {
      if (placed.has(step.id)) continue;
      if (
        !step.needs.includes(step.id) &&
        step.needs.every((n) => !ids.has(n) || placed.has(n))
      ) {
        placed.add(step.id);
        order.push(step.id);
        progressed = true;
        break;
      }
    }
  }
  return { order, cyclic: steps.filter((s) => !placed.has(s.id)).map((s) => s.id) };
}

/** Every step that must finish before `id` (transitively). */
export function ancestors(steps: NeedsOnly[], id: string): Set<string> {
  const byId = new Map(steps.map((s) => [s.id, s]));
  const seen = new Set<string>();
  const stack = [...(byId.get(id)?.needs ?? [])];
  while (stack.length) {
    const current = stack.pop()!;
    if (seen.has(current) || current === id || !byId.has(current)) continue;
    seen.add(current);
    stack.push(...byId.get(current)!.needs);
  }
  return seen;
}

/** Every step that waits for `id` (transitively). */
export function descendants(steps: NeedsOnly[], id: string): Set<string> {
  const seen = new Set<string>();
  const stack = [id];
  while (stack.length) {
    const current = stack.pop()!;
    for (const step of steps) {
      if (step.needs.includes(current) && !seen.has(step.id) && step.id !== id) {
        seen.add(step.id);
        stack.push(step.id);
      }
    }
  }
  return seen;
}

/** Would making `target` wait for `source` close a loop? */
export function wouldCreateCycle(steps: NeedsOnly[], source: string, target: string): boolean {
  return source === target || descendants(steps, target).has(source);
}

function reachesItself(steps: NeedsOnly[], id: string): boolean {
  const byId = new Map(steps.map((s) => [s.id, s]));
  const seen = new Set<string>();
  const stack = [...(byId.get(id)?.needs ?? [])];
  while (stack.length) {
    const current = stack.pop()!;
    if (current === id) return true;
    if (seen.has(current) || !byId.has(current)) continue;
    seen.add(current);
    stack.push(...byId.get(current)!.needs);
  }
  return false;
}

/** Steps that sit on a dependency cycle (each can reach itself). */
export function cycleMembers(steps: NeedsOnly[]): Set<string> {
  const blocked = new Set(topoOrder(steps).cyclic);
  const sub = steps.filter((s) => blocked.has(s.id));
  return new Set(sub.filter((s) => reachesItself(sub, s.id)).map((s) => s.id));
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
}

export function edgeId(source: string, target: string): string {
  return `${source}>${target}`;
}

/** The edges drawn on the canvas. Start -> root edges are derived from `needs: []`, never stored. */
export function edgesOf(steps: NeedsOnly[]): GraphEdge[] {
  const ids = new Set(steps.map((s) => s.id));
  const edges: GraphEdge[] = [];
  for (const step of steps) {
    const needs = [...new Set(step.needs)].filter((n) => ids.has(n) && n !== step.id);
    if (needs.length === 0) {
      edges.push({ id: edgeId(START, step.id), source: START, target: step.id });
    }
    for (const need of needs) {
      edges.push({ id: edgeId(need, step.id), source: need, target: step.id });
    }
  }
  return edges;
}

// ---------------------------------------------------------------------------
// Edits (all return a new document)
// ---------------------------------------------------------------------------

export function uniqueId(base: string, taken: Iterable<string>): string {
  const ids = new Set(taken);
  if (!ids.has(base)) return base;
  const stem = base.replace(/_\d+$/, "");
  for (let n = 2; ; n++) {
    const suffix = `_${n}`;
    const candidate = `${stem.slice(0, 40 - suffix.length)}${suffix}`;
    if (!ids.has(candidate)) return candidate;
  }
}

function replaceStep(
  doc: BuilderDoc,
  id: string,
  next: (step: BuilderStep) => BuilderStep,
): BuilderDoc {
  return { ...doc, steps: doc.steps.map((s) => (s.id === id ? next(s) : s)) };
}

export function updateStep(
  doc: BuilderDoc,
  id: string,
  patch: Partial<Pick<BuilderStep, "params" | "when" | "needs">>,
): BuilderDoc {
  return replaceStep(doc, id, (s) => ({ ...s, ...patch }));
}

export function setParam(doc: BuilderDoc, id: string, name: string, value: unknown): BuilderDoc {
  return replaceStep(doc, id, (s) => ({ ...s, params: { ...s.params, [name]: value } }));
}

export interface AddStepOptions {
  /** Wire the new step after this node (a step id or START). */
  after?: string;
  /** Insert the new step in the middle of this edge. */
  onEdge?: { source: string; target: string };
  /** Where the node was dropped; kept only when the layout is manual. */
  position?: XY;
}

/** The step "Add" appends to when nothing is selected: the last one in run order. */
export function lastStepId(doc: BuilderDoc): string | undefined {
  const { order, cyclic } = topoOrder(doc.steps);
  return [...order, ...cyclic].pop();
}

export function addStep(
  doc: BuilderDoc,
  kind: WorkflowStepKind,
  catalog: StepKindInfo[],
  options: AddStepOptions = {},
): { doc: BuilderDoc; id: string } {
  const info = catalog.find((c) => c.kind === kind);
  const id = uniqueId(
    kind,
    doc.steps.map((s) => s.id),
  );
  const params: Record<string, unknown> = {};
  for (const p of info?.params ?? []) {
    if (p.default !== null && p.default !== undefined) params[p.name] = p.default;
  }
  const upstream = options.onEdge ? options.onEdge.source : options.after;
  const needs = upstream && upstream !== START ? [upstream] : [];
  const hasParam = (name: string) => info?.params.some((p) => p.name === name) ?? false;
  if (needs.length && hasParam("input")) {
    params.input = `{{steps.${needs[0]}.output}}`;
  } else if (!needs.length) {
    const file = doc.inputs.find((f) => f.type === "file");
    if (file && hasParam("document")) params.document = `{{input.${file.name}}}`;
  }
  let steps: BuilderStep[] = [...doc.steps, { id, kind, params, needs, when: "" }];
  if (options.onEdge) {
    const { source, target } = options.onEdge;
    steps = steps.map((s) => {
      if (s.id !== target) return s;
      const rest = s.needs.filter((n) => n !== source);
      return { ...s, needs: source === START ? [id] : [...rest, id] };
    });
  }
  const positions =
    options.position && !doc.autoLayout
      ? { ...doc.positions, [id]: options.position }
      : doc.positions;
  return { doc: { ...doc, steps, positions }, id };
}

/** Removes steps; whatever waited for a removed step now waits for what that step waited for. */
export function removeSteps(doc: BuilderDoc, ids: string[]): BuilderDoc {
  let steps = doc.steps;
  for (const id of ids) {
    const gone = steps.find((s) => s.id === id);
    if (!gone) continue;
    steps = steps
      .filter((s) => s.id !== id)
      .map((s) =>
        s.needs.includes(id)
          ? {
              ...s,
              needs: [...new Set(s.needs.flatMap((n) => (n === id ? gone.needs : [n])))].filter(
                (n) => n !== s.id,
              ),
            }
          : s,
      );
  }
  const positions = Object.fromEntries(
    Object.entries(doc.positions).filter(([id]) => !ids.includes(id)),
  );
  return { ...doc, steps, positions };
}

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function mapStrings(value: unknown, fn: (text: string) => string): unknown {
  if (typeof value === "string") return fn(value);
  if (Array.isArray(value)) return value.map((v) => mapStrings(v, fn));
  if (isRecord(value)) {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, mapStrings(v, fn)]));
  }
  return value;
}

function retargetRefs(step: BuilderStep, renames: Map<string, string>): BuilderStep {
  if (renames.size === 0) return step;
  const fn = (text: string) =>
    text.replace(/(\{\{\s*steps\.)([A-Za-z0-9_-]+)(?=[.\s}])/g, (match, head: string, id: string) =>
      renames.has(id) ? `${head}${renames.get(id)}` : match,
    );
  return {
    ...step,
    params: mapStrings(step.params, fn) as Record<string, unknown>,
    when: fn(step.when),
  };
}

/** Lowercase letters, digits and underscores, starting with a letter. */
export function sanitizeStepId(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^[^a-z]+/, "")
    .replace(/_+$/, "")
    .slice(0, 40);
}

/** Renames a step and everything that points at it: dependencies, references, its position. */
export function renameStep(doc: BuilderDoc, from: string, to: string): BuilderDoc {
  if (from === to || !STEP_ID_RE.test(to) || doc.steps.some((s) => s.id === to)) return doc;
  const renames = new Map([[from, to]]);
  const steps = doc.steps.map((s) =>
    retargetRefs(
      { ...s, id: s.id === from ? to : s.id, needs: s.needs.map((n) => (n === from ? to : n)) },
      renames,
    ),
  );
  const positions = Object.fromEntries(
    Object.entries(doc.positions).map(([id, p]) => [id === from ? to : id, p]),
  );
  return { ...doc, steps, positions };
}

/** Makes `target` wait for `source`. Connecting from Start makes it a root. Refuses loops. */
export function connect(doc: BuilderDoc, source: string, target: string): BuilderDoc {
  if (target === START || !doc.steps.some((s) => s.id === target)) return doc;
  if (source === START) return replaceStep(doc, target, (s) => ({ ...s, needs: [] }));
  if (!doc.steps.some((s) => s.id === source)) return doc;
  if (wouldCreateCycle(doc.steps, source, target)) return doc;
  return replaceStep(doc, target, (s) =>
    s.needs.includes(source) ? s : { ...s, needs: [...s.needs, source] },
  );
}

export function disconnect(doc: BuilderDoc, source: string, target: string): BuilderDoc {
  if (source === START) return doc;
  return replaceStep(doc, target, (s) => ({ ...s, needs: s.needs.filter((n) => n !== source) }));
}

/**
 * Adds copies of `copied` (from this document or a clipboard). Links and
 * references between the copies follow the copies; links to other steps are
 * kept when those steps still exist.
 */
export function pasteSteps(
  doc: BuilderDoc,
  copied: BuilderStep[],
  offset: XY = { x: 32, y: 32 },
): { doc: BuilderDoc; ids: string[] } {
  const existing = new Set(doc.steps.map((s) => s.id));
  const taken = new Set(existing);
  const renames = new Map<string, string>();
  for (const step of copied) {
    const id = uniqueId(step.id, taken);
    taken.add(id);
    renames.set(step.id, id);
  }
  const positions = { ...doc.positions };
  const added = copied.map((step) => {
    const id = renames.get(step.id)!;
    const from = doc.positions[step.id];
    if (from) positions[id] = { x: from.x + offset.x, y: from.y + offset.y };
    return retargetRefs(
      {
        ...step,
        id,
        params: JSON.parse(JSON.stringify(step.params)) as Record<string, unknown>,
        needs: step.needs
          .filter((n) => renames.has(n) || existing.has(n))
          .map((n) => renames.get(n) ?? n),
      },
      renames,
    );
  });
  return {
    doc: { ...doc, steps: [...doc.steps, ...added], positions },
    ids: added.map((s) => s.id),
  };
}

export function addNote(doc: BuilderDoc, at: XY): { doc: BuilderDoc; id: string } {
  const id = uniqueId(
    "note_1",
    doc.notes.map((n) => n.id),
  );
  return { doc: { ...doc, notes: [...doc.notes, { id, text: "", ...at, w: 200, h: 120 }] }, id };
}

export function isNoteId(id: string): boolean {
  return id.startsWith("note_");
}

// ---------------------------------------------------------------------------
// Layered layout
// ---------------------------------------------------------------------------

export type Orientation = "LR" | "TB";

export interface LayoutOptions {
  orientation?: Orientation;
  nodeW?: number;
  nodeH?: number;
  startW?: number;
  startH?: number;
  /** Gap between two levels. */
  gapMain?: number;
  /** Gap between two items of one level. */
  gapCross?: number;
  /** Width of the lane a long edge gets in each level it crosses. */
  lane?: number;
  /** Omit the Start node (previews of a bare step list). */
  noStart?: boolean;
}

export interface EdgeRoute {
  /** One pass-through segment per crossed level: the edge enters at `in`, leaves at `out`. */
  waypoints: { in: XY; out: XY }[];
}

export interface GraphLayout {
  start: XY;
  nodes: Record<string, XY>;
  routes: Record<string, EdgeRoute>;
  depth: Record<string, number>;
  width: number;
  height: number;
  nodeW: number;
  nodeH: number;
  startW: number;
  startH: number;
  orientation: Orientation;
}

/**
 * Places steps in levels by depth (longest path from Start): columns when
 * left-to-right, rows when top-down. Inside a level, items are ordered by the
 * mean position of what precedes them, which keeps crossings low. An edge that
 * skips levels gets its own lane in every level it crosses, so it never runs
 * under a node. Deterministic: same steps in, same coordinates out.
 */
export function layoutGraph(steps: NeedsOnly[], options: LayoutOptions = {}): GraphLayout {
  const orientation = options.orientation ?? "LR";
  const lr = orientation === "LR";
  const nodeW = options.nodeW ?? 240;
  const nodeH = options.nodeH ?? 88;
  const startW = options.noStart ? 0 : (options.startW ?? 176);
  const startH = options.noStart ? 0 : (options.startH ?? 64);
  const gapMain = options.gapMain ?? (lr ? 96 : 40);
  const gapCross = options.gapCross ?? (lr ? 32 : 24);
  const lane = options.lane ?? 16;

  const byId = new Map(steps.map((s) => [s.id, s]));
  const parents = (s: NeedsOnly) => [...new Set(s.needs)].filter((n) => byId.has(n) && n !== s.id);
  const depth = new Map<string, number>();
  const visiting = new Set<string>();
  const depthOf = (id: string): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (visiting.has(id)) return -1; // a cycle: break it here, validation reports it
    visiting.add(id);
    const value = Math.max(0, ...parents(byId.get(id)!).map((p) => depthOf(p) + 1));
    visiting.delete(id);
    depth.set(id, value);
    return value;
  };
  steps.forEach((s) => depthOf(s.id));

  type Item = { key: string; step: boolean; prev: string[] };
  const levelCount = Math.max(1, ...steps.map((s) => depth.get(s.id)! + 1));
  const levels: Item[][] = Array.from({ length: levelCount }, () => []);
  const items = new Map<string, Item>();
  for (const s of steps) {
    if (items.has(s.id)) continue;
    const item: Item = { key: s.id, step: true, prev: [] };
    levels[depth.get(s.id)!].push(item);
    items.set(s.id, item);
  }
  const chains: { source: string; target: string; via: string[] }[] = [];
  for (const s of steps) {
    for (const p of parents(s)) {
      const via: string[] = [];
      let before = p;
      for (let lv = depth.get(p)! + 1; lv < depth.get(s.id)!; lv++) {
        const waypoint: Item = { key: `~${p}>${s.id}@${lv}`, step: false, prev: [before] };
        levels[lv].push(waypoint);
        items.set(waypoint.key, waypoint);
        via.push(waypoint.key);
        before = waypoint.key;
      }
      items.get(s.id)!.prev.push(before);
      chains.push({ source: p, target: s.id, via });
    }
  }

  const crossSize = (it: Item) => (it.step ? (lr ? nodeH : nodeW) : lane);
  const slot = new Map<string, number>();
  levels.forEach((list, lv) => {
    if (lv > 0) {
      const mean = (it: Item) =>
        it.prev.length
          ? it.prev.reduce((sum, k) => sum + (slot.get(k) ?? 0), 0) / it.prev.length
          : 0;
      const keyed = list.map((it, index) => ({ it, index, mean: mean(it) }));
      keyed.sort((a, b) => a.mean - b.mean || a.index - b.index);
      list.splice(0, list.length, ...keyed.map((k) => k.it));
    }
    let cursor = 0;
    for (const it of list) {
      slot.set(it.key, cursor + crossSize(it) / 2);
      cursor += crossSize(it) + gapCross;
    }
  });

  const mainNode = lr ? nodeW : nodeH;
  const mainStart = lr ? startW : startH;
  const crossStart = lr ? startH : startW;
  const span = (list: Item[]) =>
    list.reduce((sum, it) => sum + crossSize(it), 0) + Math.max(0, list.length - 1) * gapCross;
  const crossAll = Math.max(crossStart, ...levels.map(span));
  const lead = options.noStart ? 0 : mainStart + gapMain;
  const mainAll = lead + levelCount * mainNode + (levelCount - 1) * gapMain;
  const xy = (main: number, cross: number): XY =>
    lr
      ? { x: Math.round(main), y: Math.round(cross) }
      : { x: Math.round(cross), y: Math.round(main) };

  const nodes: Record<string, XY> = {};
  const lanes = new Map<string, { in: XY; out: XY }>();
  levels.forEach((list, lv) => {
    const main0 = lead + lv * (mainNode + gapMain);
    let cursor = (crossAll - span(list)) / 2;
    for (const it of list) {
      const size = crossSize(it);
      if (it.step) nodes[it.key] = xy(main0, cursor);
      else {
        lanes.set(it.key, {
          in: xy(main0, cursor + size / 2),
          out: xy(main0 + mainNode, cursor + size / 2),
        });
      }
      cursor += size + gapCross;
    }
  });

  const routes: Record<string, EdgeRoute> = {};
  for (const chain of chains) {
    if (chain.via.length) {
      routes[edgeId(chain.source, chain.target)] = {
        waypoints: chain.via.map((key) => lanes.get(key)!),
      };
    }
  }
  const size = xy(mainAll, crossAll);
  return {
    start: xy(0, (crossAll - crossStart) / 2),
    nodes,
    routes,
    depth: Object.fromEntries(depth),
    width: size.x,
    height: size.y,
    nodeW,
    nodeH,
    startW,
    startH,
    orientation,
  };
}

/** SVG path of an edge between two anchor points, through its lanes if it has any. */
export function edgePath(from: XY, to: XY, route: EdgeRoute | undefined, lr: boolean): string {
  const curve = (a: XY, b: XY) => {
    if (lr) {
      const k = Math.max(32, Math.abs(b.x - a.x) * 0.5);
      return `C${a.x + k},${a.y} ${b.x - k},${b.y} ${b.x},${b.y}`;
    }
    const k = Math.max(20, Math.abs(b.y - a.y) * 0.5);
    return `C${a.x},${a.y + k} ${b.x},${b.y - k} ${b.x},${b.y}`;
  };
  let d = `M${from.x},${from.y}`;
  let at = from;
  for (const w of route?.waypoints ?? []) {
    d += ` ${curve(at, w.in)} L${w.out.x},${w.out.y}`;
    at = w.out;
  }
  return `${d} ${curve(at, to)}`;
}

// ---------------------------------------------------------------------------
// Templates and variables
// ---------------------------------------------------------------------------

// Same path syntax as the executor's renderer.
const TEMPLATE_SRC = "\\{\\{\\s*([A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z0-9_-]+)*)\\s*\\}\\}";

export function templatePaths(text: string): string[] {
  return [...text.matchAll(new RegExp(TEMPLATE_SRC, "g"))].map((m) => m[1]);
}

export function collectStrings(value: unknown): string[] {
  if (typeof value === "string") return [value];
  if (Array.isArray(value)) return value.flatMap(collectStrings);
  if (isRecord(value)) return Object.values(value).flatMap(collectStrings);
  return [];
}

/** Step ids a text references through `{{steps.<id>...}}`. */
export function stepRefs(text: string): string[] {
  return [...text.matchAll(/\{\{\s*steps\.([A-Za-z0-9_-]+)/g)].map((m) => m[1]);
}

export interface RefIssue {
  ref: string;
  reason: "self" | "unknown" | "not_upstream";
}

/** References in `text` that the step `stepId` cannot read. */
export function badStepRefs(doc: BuilderDoc, stepId: string, text: string): RefIssue[] {
  const upstream = ancestors(doc.steps, stepId);
  const ids = new Set(doc.steps.map((s) => s.id));
  const issues: RefIssue[] = [];
  for (const ref of new Set(stepRefs(text))) {
    if (ref === stepId) issues.push({ ref, reason: "self" });
    else if (!ids.has(ref)) issues.push({ ref, reason: "unknown" });
    else if (!upstream.has(ref)) issues.push({ ref, reason: "not_upstream" });
  }
  return issues;
}

export interface VariableOption {
  /** "input" or the id of the upstream step. */
  group: string;
  label: string;
  /** The template to insert, e.g. `{{steps.parse.output.text}}`. */
  value: string;
  type: string;
  description: string;
}

/** What `stepId` may read: the workflow inputs, then each upstream step's output fields in run order. */
export function variableOptions(
  doc: BuilderDoc,
  stepId: string,
  catalog: StepKindInfo[],
): VariableOption[] {
  const options: VariableOption[] = doc.inputs.map((field) => ({
    group: "input",
    label: field.name,
    value: `{{input.${field.name}}}`,
    type: field.type,
    description: field.description ?? "",
  }));
  const upstream = ancestors(doc.steps, stepId);
  for (const id of topoOrder(doc.steps).order) {
    if (!upstream.has(id)) continue;
    const step = doc.steps.find((s) => s.id === id)!;
    const info = catalog.find((c) => c.kind === step.kind);
    options.push({
      group: id,
      label: "output",
      value: `{{steps.${id}.output}}`,
      type: "object",
      description: "The whole output of this step.",
    });
    for (const out of info?.outputs ?? []) {
      options.push({
        group: id,
        label: `output.${out.path}`,
        value: `{{steps.${id}.output.${out.path}}}`,
        type: out.type,
        description: out.description,
      });
    }
  }
  return options;
}

/** `text` with `insert` placed at the selection; also where the caret should land. */
export function insertAt(
  text: string,
  insert: string,
  selectionStart: number | null,
  selectionEnd: number | null = selectionStart,
): { text: string; caret: number } {
  const start = Math.min(selectionStart ?? text.length, text.length);
  const end = Math.max(start, Math.min(selectionEnd ?? start, text.length));
  return { text: text.slice(0, start) + insert + text.slice(end), caret: start + insert.length };
}

function resolvePath(path: string, context: unknown): { found: boolean; value?: unknown } {
  let current: unknown = context;
  for (const part of path.split(".")) {
    if (isRecord(current) && part in current) current = current[part];
    else if (Array.isArray(current) && /^\d+$/.test(part) && Number(part) < current.length) {
      current = current[Number(part)];
    } else return { found: false };
  }
  return { found: true, value: current };
}

/**
 * Renders templates the way the executor does: a string that is exactly one
 * `{{path}}` becomes the referenced value (type kept); inside a longer string
 * it is interpolated. Only paths under the roots present in `context` are
 * rendered; those that do not resolve are left as written and listed.
 */
export function renderTemplates(
  value: unknown,
  context: Record<string, unknown>,
): { value: unknown; missing: string[] } {
  const missing: string[] = [];
  const whole = new RegExp(`^${TEMPLATE_SRC}$`);
  const lookup = (path: string): { found: boolean; value?: unknown } => {
    if (!(path.split(".")[0] in context)) return { found: false };
    const hit = resolvePath(path, context);
    if (!hit.found) missing.push(path);
    return hit;
  };
  const render = (text: string): unknown => {
    const exact = whole.exec(text.trim());
    if (exact) {
      const hit = lookup(exact[1]);
      return hit.found ? hit.value : text;
    }
    return text.replace(new RegExp(TEMPLATE_SRC, "g"), (match, path: string) => {
      const hit = lookup(path);
      if (!hit.found) return match;
      return typeof hit.value === "string" ? hit.value : JSON.stringify(hit.value);
    });
  };
  const walk = (v: unknown): unknown => {
    if (typeof v === "string") return render(v);
    if (Array.isArray(v)) return v.map(walk);
    if (isRecord(v)) return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, walk(x)]));
    return v;
  };
  return { value: walk(value), missing: [...new Set(missing)] };
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

export type ProblemCode =
  | "name"
  | "no_steps"
  | "duplicate_id"
  | "invalid_id"
  | "unknown_kind"
  | "missing_param"
  | "unknown_need"
  | "cycle"
  | "unreachable"
  | "unknown_ref"
  | "not_upstream_ref"
  | "self_ref"
  | "condition"
  | "input_field"
  | "undeclared_input"
  | "server";

export interface Problem {
  level: "error" | "warning";
  code: ProblemCode;
  /** English message with `{name}` placeholders, a key of the i18n catalog. */
  message: string;
  vars?: Record<string, string>;
  /** Node to focus: a step id or START. Absent for workflow-level problems. */
  nodeId?: string;
  field?: string;
}

function conditionProblem(when: string): string | null {
  const count = templatePaths(when).length;
  const opens = when.split("{{").length - 1;
  const closes = when.split("}}").length - 1;
  if (opens !== count || closes !== count) {
    return "The condition of “{step}” has a malformed {{...}} reference.";
  }
  if (count === 0) {
    return "The condition of “{step}” must reference a value, such as a step output.";
  }
  return null;
}

/** Everything wrong with the document. Errors block saving; warnings do not. */
export function validateDoc(doc: BuilderDoc, catalog: StepKindInfo[]): Problem[] {
  const problems: Problem[] = [];
  const error = (p: Omit<Problem, "level">) => problems.push({ level: "error", ...p });
  const name = doc.name.trim();
  if (!name) error({ code: "name", message: "Give the workflow a name.", field: "name" });
  else if (!WORKFLOW_NAME_RE.test(name)) {
    error({
      code: "name",
      message:
        "The workflow name takes lowercase letters, digits and dashes, starting with a letter.",
      field: "name",
    });
  } else if (RESERVED_NAMES.includes(name)) {
    error({ code: "name", message: "“{name}” is a reserved name.", vars: { name }, field: "name" });
  }
  if (doc.steps.length === 0) {
    error({ code: "no_steps", message: "Add at least one step.", nodeId: START });
  }

  const declared = new Set<string>();
  for (const field of doc.inputs) {
    if (!INPUT_NAME_RE.test(field.name)) {
      error({
        code: "input_field",
        message: "Input field “{name}” needs a name made of letters, digits and underscores.",
        vars: { name: field.name },
        nodeId: START,
      });
    } else if (declared.has(field.name)) {
      error({
        code: "input_field",
        message: "Input field “{name}” is declared twice.",
        vars: { name: field.name },
        nodeId: START,
      });
    }
    declared.add(field.name);
  }

  const ids = new Set(doc.steps.map((s) => s.id));
  const cyclic = cycleMembers(doc.steps);
  const blocked = new Set(topoOrder(doc.steps).cyclic);
  const seen = new Set<string>();
  for (const step of doc.steps) {
    const at = { nodeId: step.id, vars: { step: step.id } };
    if (seen.has(step.id)) {
      error({ code: "duplicate_id", message: "Two steps are named “{step}”.", ...at });
    }
    seen.add(step.id);
    if (!STEP_ID_RE.test(step.id)) {
      error({
        code: "invalid_id",
        message:
          "“{step}” is not a valid step name (lowercase letters, digits and underscores, starting with a letter).",
        ...at,
      });
    }
    const info = catalog.find((c) => c.kind === step.kind);
    if (!info) {
      error({
        code: "unknown_kind",
        message: "“{step}” uses a step type this server does not know ({kind}).",
        nodeId: step.id,
        vars: { step: step.id, kind: String(step.kind) },
      });
    }
    for (const param of info?.params ?? []) {
      const value = step.params[param.name];
      const empty =
        value === undefined ||
        value === null ||
        value === "" ||
        (Array.isArray(value) && value.length === 0);
      if (param.required && empty) {
        error({
          code: "missing_param",
          message: "“{step}” needs a value for “{param}”.",
          nodeId: step.id,
          field: param.name,
          vars: { step: step.id, param: param.name },
        });
      }
    }
    for (const need of step.needs) {
      if (!ids.has(need)) {
        error({
          code: "unknown_need",
          message: "“{step}” runs after “{need}”, which does not exist.",
          nodeId: step.id,
          field: "needs",
          vars: { step: step.id, need },
        });
      }
    }
    if (cyclic.has(step.id)) {
      error({
        code: "cycle",
        message: "“{step}” is part of a loop: it waits for a step that waits for it.",
        field: "needs",
        ...at,
      });
    } else if (blocked.has(step.id) || step.needs.some((n) => !ids.has(n))) {
      error({
        code: "unreachable",
        message: "“{step}” can never run: something it waits for never finishes.",
        field: "needs",
        ...at,
      });
    }
    const texts: { field: string; text: string }[] = [
      ...Object.entries(step.params).flatMap(([field, value]) =>
        collectStrings(value).map((text) => ({ field, text })),
      ),
      ...(step.when.trim() ? [{ field: "when", text: step.when }] : []),
    ];
    for (const { field, text } of texts) {
      for (const issue of badStepRefs(doc, step.id, text)) {
        const vars = { step: step.id, ref: issue.ref };
        const base = { nodeId: step.id, field, vars };
        if (issue.reason === "self") {
          error({ code: "self_ref", message: "“{step}” references its own output.", ...base });
        } else if (issue.reason === "unknown") {
          error({
            code: "unknown_ref",
            message: "“{step}” references “{ref}”, which does not exist.",
            ...base,
          });
        } else {
          error({
            code: "not_upstream_ref",
            message: "“{step}” references “{ref}”, which does not run before it.",
            ...base,
          });
        }
      }
      for (const path of templatePaths(text)) {
        const [root, inputName] = path.split(".");
        if (root === "input" && inputName && !inputName.startsWith("_") && !declared.has(inputName)) {
          problems.push({
            level: "warning",
            code: "undeclared_input",
            message: "“{step}” reads the input “{name}”, which is not declared on Start.",
            nodeId: step.id,
            field,
            vars: { step: step.id, name: inputName },
          });
        }
      }
    }
    if (step.when.trim()) {
      const message = conditionProblem(step.when);
      if (message) error({ code: "condition", message, field: "when", ...at });
    }
  }
  return problems;
}

/** A server validation issue (`steps[2].params.model`) pinned to the step it names. */
export function serverProblem(
  issue: { path: string; message: string },
  spec: WorkflowDefinitionInput,
): Problem {
  const match = /^steps\[(\d+)\](?:\.(?:params\.)?([A-Za-z0-9_]+))?/.exec(issue.path);
  const step = match ? spec.steps[Number(match[1])] : undefined;
  const where = step ? `${step.id}${match?.[2] ? `.${match[2]}` : ""}` : issue.path;
  return {
    level: "error",
    code: "server",
    message: "{path}: {message}",
    vars: { path: where, message: issue.message },
    nodeId: step?.id,
    field: match?.[2],
  };
}

// ---------------------------------------------------------------------------
// External writes, dry runs, single-step tests
// ---------------------------------------------------------------------------

/** Steps that send data outside the platform. */
export function externalWriteSteps(doc: BuilderDoc, catalog: StepKindInfo[]): string[] {
  const writers = new Set(catalog.filter((c) => c.writes_external).map((c) => c.kind));
  return doc.steps.filter((s) => writers.has(s.kind)).map((s) => s.id);
}

export interface RunPlan {
  /** The spec actually sent to the executor. */
  spec: WorkflowDefinitionInput;
  /** Steps left out because they write outside the platform. */
  simulated: string[];
  /** Steps left out because they wait for a simulated step. */
  blocked: string[];
}

/**
 * A test run of the editor's current state. With `dryRun`, steps that write
 * outside the platform are left out of the spec (with whatever waits for
 * them), so a test can never send anything, whatever the executor supports.
 */
export function planRun(doc: BuilderDoc, catalog: StepKindInfo[], dryRun: boolean): RunPlan {
  const simulated = dryRun ? externalWriteSteps(doc, catalog) : [];
  const blocked = new Set<string>();
  for (const id of simulated) for (const d of descendants(doc.steps, id)) blocked.add(d);
  for (const id of simulated) blocked.delete(id);
  const dropped = new Set([...simulated, ...blocked]);
  const kept = { ...doc, steps: doc.steps.filter((s) => !dropped.has(s.id)) };
  return { spec: toSpec(kept), simulated, blocked: [...blocked] };
}

/**
 * One step as a runnable spec, its upstream references replaced by the
 * outputs recorded in `run`. `missing` lists references that run has no value
 * for. `{{input...}}` references stay templates: the executor renders them
 * from the run input.
 */
export function planStepTest(
  doc: BuilderDoc,
  stepId: string,
  run: Pick<BuilderRun, "input" | "steps"> | null,
): { spec: WorkflowDefinitionInput; input: Record<string, unknown>; missing: string[] } | null {
  const step = doc.steps.find((s) => s.id === stepId);
  if (!step) return null;
  const outputs: Record<string, unknown> = {};
  for (const result of run?.steps ?? []) {
    if (result.status === "succeeded") outputs[result.id] = { output: result.output };
  }
  const rendered = renderTemplates(step.params, { steps: outputs });
  const single: BuilderDoc = {
    ...doc,
    steps: [
      { ...step, params: rendered.value as Record<string, unknown>, needs: [], when: "" },
    ],
  };
  return { spec: toSpec(single), input: run?.input ?? {}, missing: rendered.missing };
}

// ---------------------------------------------------------------------------
// Runs shown on the canvas
// ---------------------------------------------------------------------------

export type NodeRunStatus = BuilderRunStatus | "simulated";

export interface NodeRunState {
  status: NodeRunStatus;
  durationMs: number | null;
  /** Why a step did not run; an i18n key. */
  reason?: string;
  output?: unknown;
  error?: string | null;
}

const TERMINAL: BuilderRunStatus[] = ["succeeded", "failed", "cancelled", "skipped"];

export function isRunActive(run: Pick<BuilderRun, "status"> | null | undefined): boolean {
  return !!run && !TERMINAL.includes(run.status);
}

export function durationMs(start?: string | null, end?: string | null): number | null {
  if (!start || !end) return null;
  const ms = Date.parse(end) - Date.parse(start);
  return Number.isFinite(ms) && ms >= 0 ? ms : null;
}

export function formatDuration(ms: number | null): string {
  if (ms === null) return "";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)} s`;
  return `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1000)} s`;
}

/**
 * The state of every step for one run. The executor only reports steps it
 * ran, so the rest is derived: while the run is active the next step in run
 * order is running and later ones are queued; once it is over, a step that
 * never ran is skipped, with the reason.
 */
export function runOverlay(
  doc: BuilderDoc,
  run: BuilderRun,
  plan?: Pick<RunPlan, "simulated" | "blocked"> | null,
): Record<string, NodeRunState> {
  const results = new Map(run.steps.map((s) => [s.id, s]));
  const active = isRunActive(run);
  const failed = run.steps.some((s) => s.status === "failed");
  const { order, cyclic } = topoOrder(doc.steps);
  const overlay: Record<string, NodeRunState> = {};
  let nextAssigned = run.status === "queued";
  for (const id of [...order, ...cyclic]) {
    const result = results.get(id);
    const step = doc.steps.find((s) => s.id === id)!;
    if (result) {
      overlay[id] = {
        status: result.status,
        durationMs: durationMs(result.started_at, result.finished_at),
        output: result.output,
        error: result.error,
        ...(result.status === "skipped"
          ? { reason: step.when ? "Skipped: its condition was not met." : "Skipped." }
          : {}),
      };
    } else if (plan?.simulated.includes(id)) {
      overlay[id] = {
        status: "simulated",
        durationMs: null,
        reason: "Simulated: this step writes outside the platform, so the test did not run it.",
      };
    } else if (plan?.blocked.includes(id)) {
      overlay[id] = {
        status: "skipped",
        durationMs: null,
        reason: "Skipped: it waits for a simulated step.",
      };
    } else if (active) {
      overlay[id] = { status: nextAssigned ? "queued" : "running", durationMs: null };
      nextAssigned = true;
    } else {
      overlay[id] = {
        status: "skipped",
        durationMs: null,
        reason:
          run.status === "cancelled"
            ? "Skipped: the run was cancelled."
            : failed
              ? "Skipped: an earlier step failed."
              : step.when
                ? "Skipped: its condition was not met."
                : "Skipped: not part of this run.",
      };
    }
  }
  return overlay;
}

// ---------------------------------------------------------------------------
// Text forms
// ---------------------------------------------------------------------------

function compactValue(value: unknown): string {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > 48 ? `${text.slice(0, 45)}...` : text;
}

/** One line per step, in run order: `id: kind(param=value, ...) <- needs  if condition`. */
export function toCompactText(doc: BuilderDoc): string {
  const spec = toSpec(doc);
  const lines = [
    `input: ${doc.inputs.map((f) => `${f.name}:${f.type}`).join(", ") || "-"}`,
    ...spec.steps.map((s) => {
      const params = Object.entries(s.params)
        .map(([k, v]) => `${k}=${compactValue(v)}`)
        .join(", ");
      const needs = s.needs?.length ? ` <- ${s.needs.join(", ")}` : "";
      const when = s.when ? `  if ${s.when}` : "";
      return `${s.id}: ${s.kind}(${params})${needs}${when}`;
    }),
  ];
  return lines.join("\n");
}

/** Parses pasted or imported JSON into a document; `error` is an i18n key. */
export function parseSpecJson(text: string): { doc: BuilderDoc | null; error: string | null } {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return { doc: null, error: "This is not valid JSON." };
  }
  if (!isRecord(raw) || !Array.isArray(raw.steps)) {
    return { doc: null, error: "A workflow needs a “steps” list." };
  }
  for (const step of raw.steps) {
    if (!isRecord(step) || typeof step.id !== "string" || typeof step.kind !== "string") {
      return { doc: null, error: "Every step needs a string id and a string kind." };
    }
  }
  return { doc: fromSpec(raw as Partial<WorkflowDefinitionInput>), error: null };
}
