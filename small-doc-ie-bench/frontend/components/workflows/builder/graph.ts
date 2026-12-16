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
  /** A sample value, shown on the trigger node. */
  example?: string;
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

/** The branch of a condition step that a step sits on. */
export interface BranchLink {
  /** Id of the condition step; always one of the step's `needs`. */
  of: string;
  name: string;
}

export interface BranchSpec {
  name: string;
  when: string;
}

export interface BuilderStep {
  id: string;
  kind: WorkflowStepKind;
  params: Record<string, unknown>;
  /** Always explicit in the editor: [] is a root (runs right after Start). */
  needs: string[];
  /** "" means unconditional. Never holds the branch test: that is `branch`. */
  when: string;
  /** Saved as `when: {{steps.<of>.output.branch}} == <name>`. */
  branch?: BranchLink | null;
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
  /** Display names of nodes (step ids, START) that differ from their id. */
  labels?: Record<string, string>;
}

/** What `WorkflowSpec.layout` holds. */
export interface BuilderLayout {
  version: 1;
  auto: boolean;
  inputs: InputField[];
  notes: NoteItem[];
  positions: Record<string, XY>;
  labels?: Record<string, string>;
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
          ...(typeof f.example === "string" && f.example ? { example: f.example } : {}),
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
  const labels: Record<string, string> = {};
  if (isRecord(layout.labels)) {
    for (const [id, value] of Object.entries(layout.labels)) {
      if (typeof value === "string" && value.trim()) labels[id] = value.trim();
    }
  }
  return { auto: layout.auto !== false, inputs, notes, positions, labels };
}

// ---------------------------------------------------------------------------
// Names, condition branches, delays
// ---------------------------------------------------------------------------

/** `send_welcome_mail` as "Send welcome mail". */
export function humanizeId(id: string): string {
  const text = id.replace(/_+/g, " ").trim();
  return text ? text[0].toUpperCase() + text.slice(1) : id;
}

/** The name a node shows: its label, else its id made readable. */
export function titleOf(doc: Pick<BuilderDoc, "labels">, id: string): string {
  return doc.labels?.[id] ?? (id === START ? "Start" : humanizeId(id));
}

/** Sets a node's display name; a name that says no more than the id is dropped. */
export function setLabel(doc: BuilderDoc, id: string, label: string): BuilderDoc {
  const labels = { ...(doc.labels ?? {}) };
  const text = label.trim();
  if (!text || text === id || (id !== START && text === humanizeId(id))) delete labels[id];
  else labels[id] = text.slice(0, 80);
  return labels[id] === doc.labels?.[id] ? doc : { ...doc, labels };
}

export const DEFAULT_BRANCH = "else";
export const BRANCH_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$/;
export const DURATION_RE = /^(?:\s*\d+(?:\.\d+)?\s*[smhd])+\s*$/i;
const BARE_WORD_RE = /^[A-Za-z_][A-Za-z0-9_-]*$/;
const CONDITION_WORDS = ["and", "or", "not", "in", "true", "false", "null", "none"];
const BRANCH_WHEN_RE =
  /^\{\{\s*steps\.([A-Za-z0-9_-]+)\.output\.branch\s*\}\}\s*==\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|([A-Za-z0-9_][A-Za-z0-9_-]*))\s*(?:and\s*\(([\s\S]*)\)\s*)?$/;

export function isCondition(step: Pick<BuilderStep, "kind"> | undefined): boolean {
  return step?.kind === "condition";
}

/** The branches a condition step declares, in the order they are tried. */
export function branchesOf(step: Pick<BuilderStep, "params">): BranchSpec[] {
  const raw = step.params.branches;
  if (!Array.isArray(raw)) return [];
  return raw.filter(isRecord).map((b) => ({
    name: typeof b.name === "string" ? b.name : "",
    when: typeof b.when === "string" ? b.when : "",
  }));
}

export function defaultBranchOf(step: Pick<BuilderStep, "params">): string {
  const name = step.params.default;
  return typeof name === "string" && name.trim() ? name.trim() : DEFAULT_BRANCH;
}

/** Every branch a condition step can take, the default one last. */
export function branchNames(step: Pick<BuilderStep, "params">): string[] {
  return [...branchesOf(step).map((b) => b.name.trim()), defaultBranchOf(step)];
}

/** The `when` that puts a step on a branch. */
export function branchWhen(link: BranchLink): string {
  const bare = BARE_WORD_RE.test(link.name) && !CONDITION_WORDS.includes(link.name.toLowerCase());
  return `{{steps.${link.of}.output.branch}} == ${bare ? link.name : JSON.stringify(link.name)}`;
}

/** Reads a `when` written by `branchWhen`, with the free condition that may follow it. */
export function parseBranchWhen(when: string): (BranchLink & { rest: string }) | null {
  const m = BRANCH_WHEN_RE.exec(when.trim());
  if (!m) return null;
  const quoted = m[2] ?? m[3];
  const name = quoted !== undefined ? quoted.replace(/\\(.)/g, "$1") : m[4];
  return { of: m[1], name, rest: (m[5] ?? "").trim() };
}

/** The `when` saved for a step: its branch test, then its own condition. */
export function savedWhen(step: Pick<BuilderStep, "when" | "branch">): string {
  const own = step.when.trim();
  if (!step.branch) return own;
  const test = branchWhen(step.branch);
  return own ? `${test} and (${own})` : test;
}

/** Seconds in "30s", "15m", "2h", "3d" or "1h 30m"; null when it is not a duration. */
export function durationSeconds(text: string): number | null {
  if (!DURATION_RE.test(text)) return null;
  const unit: Record<string, number> = { s: 1, m: 60, h: 3600, d: 86400 };
  let total = 0;
  for (const m of text.matchAll(/(\d+(?:\.\d+)?)\s*([smhd])/gi)) {
    total += Number(m[1]) * unit[m[2].toLowerCase()];
  }
  return total > 0 ? total : null;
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

/** A Start field for an `{{input.<name>}}` reference nobody declared. */
function inferredInput(name: string): InputField {
  return { name, type: /doc|file|pdf|image|scan/i.test(name) ? "file" : "text" };
}

/**
 * An assistant proposal on the current workflow. A proposal without layout
 * keeps the workflow's settings and layout, and Start follows the new steps:
 * every referenced input is declared and, on a workflow that had no steps yet,
 * the placeholder inputs nothing reads are dropped.
 */
export function withProposal(
  current: WorkflowDefinitionInput,
  proposal: Partial<WorkflowDefinitionInput>,
): WorkflowDefinitionInput {
  if (isRecord(proposal.layout)) return { ...current, ...proposal };
  const doc = fromSpec({ ...current, ...proposal, layout: current.layout });
  const used = referencedInputs(doc.steps);
  const kept = current.steps?.length
    ? doc.inputs
    : doc.inputs.filter((field) => used.includes(field.name));
  const missing = used.filter((name) => !kept.some((f) => f.name === name)).map(inferredInput);
  return toSpec({ ...doc, inputs: [...kept, ...missing] });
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
  for (const step of steps) {
    const link = step.when ? parseBranchWhen(step.when) : null;
    if (!link || !step.needs.includes(link.of)) continue;
    if (!isCondition(steps.find((s) => s.id === link.of))) continue;
    step.branch = { of: link.of, name: link.name };
    step.when = link.rest;
  }
  const layout = parseLayout(spec.layout);
  const ids = new Set(steps.map((s) => s.id));
  const hasLayout = isRecord(spec.layout);
  const labels = Object.fromEntries(
    Object.entries(layout.labels ?? {}).filter(([id]) => ids.has(id) || id === START),
  );
  return {
    name: spec.name ?? "",
    description: spec.description ?? "",
    enabled: spec.enabled ?? true,
    steps,
    inputs: hasLayout ? layout.inputs : referencedInputs(steps).map(inferredInput),
    notes: layout.notes,
    positions: Object.fromEntries(
      Object.entries(layout.positions).filter(([id]) => ids.has(id) || id === START),
    ),
    autoLayout: layout.auto,
    ...(Object.keys(labels).length ? { labels } : {}),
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
      ...(savedWhen(step) ? { when: savedWhen(step) } : {}),
    };
  });
  const layout: BuilderLayout = {
    version: 1,
    auto: doc.autoLayout,
    inputs: doc.inputs,
    notes: doc.notes,
    positions: doc.positions,
    ...(Object.keys(doc.labels ?? {}).length ? { labels: doc.labels } : {}),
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
  /** The branch of the source condition this edge leaves from. */
  branch?: string;
}

export function edgeId(source: string, target: string): string {
  return `${source}>${target}`;
}

/** The edges drawn on the canvas. Start -> root edges are derived from `needs: []`, never stored. */
export function edgesOf(steps: (NeedsOnly & Pick<BuilderStep, "branch">)[]): GraphEdge[] {
  const ids = new Set(steps.map((s) => s.id));
  const edges: GraphEdge[] = [];
  for (const step of steps) {
    const needs = [...new Set(step.needs)].filter((n) => ids.has(n) && n !== step.id);
    if (needs.length === 0) {
      edges.push({ id: edgeId(START, step.id), source: START, target: step.id });
    }
    for (const need of needs) {
      edges.push({
        id: edgeId(need, step.id),
        source: need,
        target: step.id,
        ...(step.branch?.of === need ? { branch: step.branch.name } : {}),
      });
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
  return replaceStep(doc, id, (s) => {
    const next = { ...s, ...patch };
    // A step that no longer waits for its condition is no longer on its branch.
    return next.branch && !next.needs.includes(next.branch.of) ? { ...next, branch: null } : next;
  });
}

export function setParam(doc: BuilderDoc, id: string, name: string, value: unknown): BuilderDoc {
  return replaceStep(doc, id, (s) => ({ ...s, params: { ...s.params, [name]: value } }));
}

export interface AddStepOptions {
  /** Wire the new step after this node (a step id or START). */
  after?: string;
  /** With `after` naming a condition step: the branch the new step sits on. */
  branch?: string;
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
  // Logic steps (condition, delay) carry no data: read the step before them.
  const isLogic = (stepKind: string) => {
    const found = catalog.find((c) => c.kind === stepKind);
    return found?.group === "logic" || found?.category === "logic";
  };
  let data = needs[0] as string | undefined;
  for (let hops = 0; data !== undefined && hops <= doc.steps.length; hops++) {
    const step = doc.steps.find((s) => s.id === data);
    if (!step || !isLogic(step.kind)) break;
    data = step.needs[0];
  }
  if (data !== undefined && hasParam("input")) {
    params.input = `{{steps.${data}.output}}`;
  } else if (data === undefined) {
    const file = doc.inputs.find((f) => f.type === "file");
    if (file && hasParam("document")) params.document = `{{input.${file.name}}}`;
  }
  const source = needs.length ? doc.steps.find((s) => s.id === needs[0]) : undefined;
  const moved = options.onEdge
    ? doc.steps.find((s) => s.id === options.onEdge!.target)?.branch
    : undefined;
  const free = source && isCondition(source) ? branchNames(source) : [];
  const firstFree =
    free.find((name) => !doc.steps.some((s) => s.branch?.of === source!.id && s.branch.name === name)) ??
    free[0];
  const branchName =
    moved && moved.of === needs[0]
      ? moved.name
      : options.onEdge
        ? undefined
        : (options.branch ?? firstFree);
  const branch: BranchLink | null =
    source && isCondition(source) && branchName !== undefined
      ? { of: source.id, name: branchName }
      : null;
  let steps: BuilderStep[] = [
    ...doc.steps,
    { id, kind, params, needs, when: "", ...(branch ? { branch } : {}) },
  ];
  if (options.onEdge) {
    const { source: from, target } = options.onEdge;
    steps = steps.map((s) => {
      if (s.id !== target) return s;
      const rest = s.needs.filter((n) => n !== from);
      return {
        ...s,
        needs: from === START ? [id] : [...rest, id],
        ...(s.branch?.of === from ? { branch: null } : {}),
      };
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
              // It takes over the removed step's place on a branch, or leaves the removed condition's.
              branch: (s.branch?.of === id ? null : s.branch) ?? gone.branch ?? null,
            }
          : s,
      );
  }
  const positions = Object.fromEntries(
    Object.entries(doc.positions).filter(([id]) => !ids.includes(id)),
  );
  const labels = Object.fromEntries(
    Object.entries(doc.labels ?? {}).filter(([id]) => !ids.includes(id)),
  );
  return { ...doc, steps, positions, ...(doc.labels ? { labels } : {}) };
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
      {
        ...s,
        id: s.id === from ? to : s.id,
        needs: s.needs.map((n) => (n === from ? to : n)),
        ...(s.branch?.of === from ? { branch: { ...s.branch, of: to } } : {}),
      },
      renames,
    ),
  );
  const rekey = <T,>(map: Record<string, T>) =>
    Object.fromEntries(Object.entries(map).map(([id, v]) => [id === from ? to : id, v]));
  return {
    ...doc,
    steps,
    positions: rekey(doc.positions),
    ...(doc.labels ? { labels: rekey(doc.labels) } : {}),
  };
}

/**
 * Makes `target` wait for `source`. Connecting from Start makes it a root.
 * From a condition step, `branch` puts the target on that branch (and moves it
 * there if it was on another one). Refuses loops.
 */
export function connect(
  doc: BuilderDoc,
  source: string,
  target: string,
  branch?: string,
): BuilderDoc {
  if (target === START || !doc.steps.some((s) => s.id === target)) return doc;
  if (source === START) {
    return replaceStep(doc, target, (s) => ({ ...s, needs: [], branch: null }));
  }
  const from = doc.steps.find((s) => s.id === source);
  if (!from) return doc;
  if (wouldCreateCycle(doc.steps, source, target)) return doc;
  const link = isCondition(from) && branch !== undefined ? { of: source, name: branch } : null;
  return replaceStep(doc, target, (s) => {
    const same = s.branch?.of === link?.of && s.branch?.name === link?.name;
    if (s.needs.includes(source) && (!link || same)) return s;
    return {
      ...s,
      needs: s.needs.includes(source) ? s.needs : [...s.needs, source],
      ...(link ? { branch: link } : {}),
    };
  });
}

export function disconnect(doc: BuilderDoc, source: string, target: string): BuilderDoc {
  if (source === START) return doc;
  return replaceStep(doc, target, (s) => ({
    ...s,
    needs: s.needs.filter((n) => n !== source),
    ...(s.branch?.of === source ? { branch: null } : {}),
  }));
}

/** Puts a step on a branch of a condition it waits for, or on none (`null`). */
export function setBranch(doc: BuilderDoc, id: string, link: BranchLink | null): BuilderDoc {
  return replaceStep(doc, id, (s) =>
    link && !s.needs.includes(link.of) ? s : { ...s, branch: link },
  );
}

/**
 * Replaces a condition step's branches. `renamed` maps old names to new ones
 * (branches and the default alike): steps on a renamed branch follow it.
 */
export function setBranches(
  doc: BuilderDoc,
  id: string,
  branches: BranchSpec[],
  renamed: Record<string, string> = {},
): BuilderDoc {
  return {
    ...doc,
    steps: doc.steps.map((s) => {
      if (s.id === id) return { ...s, params: { ...s.params, branches } };
      if (s.branch?.of === id && Object.hasOwn(renamed, s.branch.name)) {
        return { ...s, branch: { of: id, name: renamed[s.branch.name] } };
      }
      return s;
    }),
  };
}

/** Renames a condition step's default branch; steps on it follow. */
export function setDefaultBranch(doc: BuilderDoc, id: string, name: string): BuilderDoc {
  const step = doc.steps.find((s) => s.id === id);
  if (!step) return doc;
  const previous = defaultBranchOf(step);
  const next = name.trim() || DEFAULT_BRANCH;
  return {
    ...doc,
    steps: doc.steps.map((s) => {
      if (s.id === id) return { ...s, params: { ...s.params, default: name } };
      if (s.branch?.of === id && s.branch.name === previous) {
        return { ...s, branch: { of: id, name: next } };
      }
      return s;
    }),
  };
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
  const labels = { ...(doc.labels ?? {}) };
  const added = copied.map((step) => {
    const id = renames.get(step.id)!;
    const from = doc.positions[step.id];
    if (from) positions[id] = { x: from.x + offset.x, y: from.y + offset.y };
    if (doc.labels?.[step.id]) labels[id] = doc.labels[step.id];
    const kept = step.branch && (renames.has(step.branch.of) || existing.has(step.branch.of));
    return retargetRefs(
      {
        ...step,
        id,
        params: JSON.parse(JSON.stringify(step.params)) as Record<string, unknown>,
        needs: step.needs
          .filter((n) => renames.has(n) || existing.has(n))
          .map((n) => renames.get(n) ?? n),
        ...(step.branch
          ? {
              branch: kept
                ? { ...step.branch, of: renames.get(step.branch.of) ?? step.branch.of }
                : null,
            }
          : {}),
      },
      renames,
    );
  });
  return {
    doc: {
      ...doc,
      steps: [...doc.steps, ...added],
      positions,
      ...(Object.keys(labels).length ? { labels } : {}),
    },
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
  /** Left-to-right only: the height of the steps that are not `nodeH` tall. */
  heights?: Record<string, number>;
  /**
   * Left-to-right only: how far below the source's top the edge to `target`
   * leaves (a condition's branch rows). Keeps targets in the order of the rows.
   */
  anchor?: (source: string, target: string) => number | undefined;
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

  type Item = { key: string; step: boolean; prev: { key: string; offset?: number }[] };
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
      let before: Item["prev"][number] = {
        key: p,
        offset: lr ? options.anchor?.(p, s.id) : undefined,
      };
      for (let lv = depth.get(p)! + 1; lv < depth.get(s.id)!; lv++) {
        const waypoint: Item = { key: `~${p}>${s.id}@${lv}`, step: false, prev: [before] };
        levels[lv].push(waypoint);
        items.set(waypoint.key, waypoint);
        via.push(waypoint.key);
        before = { key: waypoint.key };
      }
      items.get(s.id)!.prev.push(before);
      chains.push({ source: p, target: s.id, via });
    }
  }

  const crossSize = (it: Item) =>
    it.step ? (lr ? (options.heights?.[it.key] ?? nodeH) : nodeW) : lane;
  const slot = new Map<string, number>();
  const top = new Map<string, number>();
  // Levels are centred on one axis, so positions compare across levels once
  // each is measured from its own middle.
  const middle = (list: Item[]) =>
    (list.reduce((sum, it) => sum + crossSize(it), 0) + Math.max(0, list.length - 1) * gapCross) /
    2;
  levels.forEach((list, lv) => {
    if (lv > 0) {
      const at = (prev: Item["prev"][number]) =>
        prev.offset !== undefined
          ? (top.get(prev.key) ?? 0) + prev.offset
          : (slot.get(prev.key) ?? 0);
      const mean = (it: Item) =>
        it.prev.length ? it.prev.reduce((sum, k) => sum + at(k), 0) / it.prev.length : 0;
      const keyed = list.map((it, index) => ({ it, index, mean: mean(it) }));
      keyed.sort((a, b) => a.mean - b.mean || a.index - b.index);
      list.splice(0, list.length, ...keyed.map((k) => k.it));
    }
    let cursor = -middle(list);
    for (const it of list) {
      top.set(it.key, cursor);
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

/**
 * SVG path of an orthogonal edge with rounded corners: out of the source along
 * the flow, across, then into the target; through its lanes if it has any.
 * `bend` moves the first crossing run along the flow (to keep sibling edges
 * apart). `mid` is a point on the path for a control.
 */
export function stepPath(
  from: XY,
  to: XY,
  route: EdgeRoute | undefined,
  lr: boolean,
  options: { radius?: number; bend?: number } = {},
): { d: string; mid: XY } {
  const radius = options.radius ?? 8;
  const lead = 16;
  // Work left-to-right; a top-down path is the same with the axes swapped.
  const flip = (p: XY): XY => (lr ? p : { x: p.y, y: p.x });
  const points: XY[] = [flip(from)];
  let mid: XY | null = null;
  const hop = (a: XY, b: XY, bend: number) => {
    if (Math.abs(a.y - b.y) < 0.5) {
      mid ??= { x: (a.x + b.x) / 2, y: a.y };
    } else if (b.x - a.x >= lead * 2) {
      const half = (b.x - a.x) / 2;
      const x = a.x + Math.max(lead, Math.min(b.x - a.x - lead, half + bend));
      points.push({ x, y: a.y }, { x, y: b.y });
      mid ??= { x, y: (a.y + b.y) / 2 };
    } else {
      // The target is behind the source: go around.
      const y = (a.y + b.y) / 2;
      points.push(
        { x: a.x + lead, y: a.y },
        { x: a.x + lead, y },
        { x: b.x - lead, y },
        { x: b.x - lead, y: b.y },
      );
      mid ??= { x: (a.x + b.x) / 2, y };
    }
    points.push(b);
  };
  let at = flip(from);
  let first = true;
  for (const w of route?.waypoints ?? []) {
    hop(at, flip(w.in), first ? (options.bend ?? 0) : 0);
    first = false;
    points.push(flip(w.out));
    at = flip(w.out);
  }
  hop(at, flip(to), first ? (options.bend ?? 0) : 0);

  const corners = points.filter(
    (p, i) => i === 0 || Math.abs(p.x - points[i - 1].x) > 0.5 || Math.abs(p.y - points[i - 1].y) > 0.5,
  );
  const out = (p: XY) => {
    const q = flip(p);
    return `${Math.round(q.x * 10) / 10},${Math.round(q.y * 10) / 10}`;
  };
  let d = `M${out(corners[0])}`;
  for (let i = 1; i < corners.length; i++) {
    const p = corners[i];
    const before = corners[i - 1];
    const after = corners[i + 1];
    const into = Math.hypot(p.x - before.x, p.y - before.y);
    const straight =
      !after ||
      (Math.abs(before.x - p.x) < 0.5 && Math.abs(after.x - p.x) < 0.5) ||
      (Math.abs(before.y - p.y) < 0.5 && Math.abs(after.y - p.y) < 0.5);
    if (straight) {
      d += ` L${out(p)}`;
      continue;
    }
    const away = Math.hypot(after.x - p.x, after.y - p.y);
    const r = Math.min(radius, into / 2, away / 2);
    const a = { x: p.x - ((p.x - before.x) / into) * r, y: p.y - ((p.y - before.y) / into) * r };
    const b = { x: p.x + ((after.x - p.x) / away) * r, y: p.y + ((after.y - p.y) / away) * r };
    d += ` L${out(a)} Q${out(p)} ${out(b)}`;
  }
  return { d, mid: flip(mid ?? { x: (corners[0].x + at.x) / 2, y: corners[0].y }) };
}

// --- Node geometry on the canvas (the layout needs it before anything renders)

export const NODE_W = 208;
export const NODE_H = 48;
export const BRANCH_ROW_H = 26;
const BRANCH_PAD = 5;
const TRIGGER_BODY_H = 37;

/** Height of a step node: a condition grows by one row per branch. */
export function stepHeight(step: Pick<BuilderStep, "kind" | "params">): number {
  if (!isCondition(step)) return NODE_H;
  return NODE_H + 1 + BRANCH_PAD * 2 + branchNames(step).length * BRANCH_ROW_H;
}

/** How far below a condition node's top the row of `branch` is centred. */
export function branchOffset(
  step: Pick<BuilderStep, "kind" | "params">,
  branch: string | undefined,
): number | undefined {
  const index = branch === undefined ? -1 : branchNames(step).indexOf(branch);
  if (index < 0) return undefined;
  return NODE_H + 1 + BRANCH_PAD + index * BRANCH_ROW_H + BRANCH_ROW_H / 2;
}

/** What the trigger node shows of the incoming payload: example values, else field names. */
export function triggerSample(doc: Pick<BuilderDoc, "inputs">): string {
  const examples = doc.inputs.map((f) => f.example?.trim()).filter((e): e is string => !!e);
  return examples.length ? examples.join(" · ") : doc.inputs.map((f) => f.name).join(", ");
}

export function startHeight(doc: Pick<BuilderDoc, "inputs">): number {
  return NODE_H + (triggerSample(doc) ? TRIGGER_BODY_H : 0);
}

/** The canvas layout of a document: compact nodes, branch rows feeding the order. */
export function canvasLayout(doc: Pick<BuilderDoc, "steps" | "inputs">): GraphLayout {
  const byId = new Map(doc.steps.map((s) => [s.id, s]));
  const heights: Record<string, number> = {};
  for (const step of doc.steps) {
    if (isCondition(step)) heights[step.id] = stepHeight(step);
  }
  return layoutGraph(doc.steps, {
    nodeW: NODE_W,
    nodeH: NODE_H,
    startW: NODE_W,
    startH: startHeight(doc),
    gapMain: 72,
    gapCross: 24,
    heights,
    anchor: (source, target) => {
      const from = byId.get(source);
      const link = byId.get(target)?.branch;
      if (!from || !isCondition(from)) return undefined;
      return branchOffset(from, link?.of === source ? link.name : undefined) ?? NODE_H / 2;
    },
  });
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
  | "branch"
  | "duration"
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
    if (isCondition(step)) {
      const branches = branchesOf(step);
      const fallback = defaultBranchOf(step);
      const taken = new Set<string>();
      if (branches.length === 0) {
        error({ code: "branch", message: "“{step}” needs at least one branch.", field: "branches", ...at });
      }
      if (!BRANCH_NAME_RE.test(fallback)) {
        error({
          code: "branch",
          message: "The default branch of “{step}” needs a name made of letters, digits, spaces, dashes and underscores.",
          field: "default",
          ...at,
        });
      }
      for (const branch of branches) {
        const name = branch.name.trim();
        const vars = { step: step.id, branch: name };
        const here = { nodeId: step.id, field: "branches", vars };
        if (!BRANCH_NAME_RE.test(name)) {
          error({
            code: "branch",
            message: "A branch of “{step}” needs a name made of letters, digits, spaces, dashes and underscores.",
            ...here,
          });
        } else if (taken.has(name) || name === fallback) {
          error({ code: "branch", message: "“{step}” has two branches named “{branch}”.", ...here });
        }
        taken.add(name);
        if (!branch.when.trim()) {
          error({
            code: "branch",
            message: "Branch “{branch}” of “{step}” needs an expression.",
            ...here,
          });
        } else if (conditionProblem(branch.when)) {
          error({
            code: "branch",
            message: "The expression of branch “{branch}” of “{step}” must reference a value, such as {{input.plan}} == pro.",
            ...here,
          });
        }
      }
    }
    const of = step.branch ? doc.steps.find((s) => s.id === step.branch!.of) : undefined;
    if (step.branch && of && !branchNames(of).includes(step.branch.name)) {
      error({
        code: "branch",
        message: "“{step}” is on branch “{branch}” of “{condition}”, which no longer exists.",
        nodeId: step.id,
        field: "needs",
        vars: { step: step.id, branch: step.branch.name, condition: of.id },
      });
    }
    const duration = step.kind === "delay" ? step.params.duration : undefined;
    if (
      typeof duration === "string" &&
      duration.trim() &&
      !duration.includes("{{") &&
      durationSeconds(duration) === null
    ) {
      error({
        code: "duration",
        message: "“{step}” needs a duration such as 30s, 15m, 2h or 3d.",
        field: "duration",
        ...at,
      });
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
  const alone = { ...step, needs: [], when: "", branch: null };
  if (isCondition(step)) {
    // Branch expressions must keep their references: the recorded outputs
    // travel in the run input and the expressions read them from there.
    const missing = renderTemplates(step.params, { steps: outputs }).missing;
    const params = mapStrings(step.params, (text) =>
      text.replace(/\{\{\s*steps\./g, "{{input._steps."),
    ) as Record<string, unknown>;
    return {
      spec: toSpec({ ...doc, steps: [{ ...alone, params }] }),
      input: { ...(run?.input ?? {}), _steps: outputs },
      missing,
    };
  }
  const rendered = renderTemplates(step.params, { steps: outputs });
  const single: BuilderDoc = {
    ...doc,
    steps: [{ ...alone, params: rendered.value as Record<string, unknown> }],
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

/** A wait in words: "3 d", "1 h 30 min", "45 s". */
export function describeWait(seconds: number): string {
  const parts: string[] = [];
  let rest = Math.round(seconds);
  for (const [unit, size] of [["d", 86400], ["h", 3600], ["min", 60], ["s", 1]] as const) {
    const count = Math.floor(rest / size);
    if (count) parts.push(`${count} ${unit}`);
    rest -= count * size;
  }
  return parts.join(" ") || "0 s";
}

export function formatDuration(ms: number | null): string {
  if (ms === null) return "";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)} s`;
  return `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1000)} s`;
}

/**
 * The state of every step for one run. The executor only reports steps it
 * ran, so the rest is derived: while the run is active a step whose
 * dependencies are all back is running and later ones are queued; once it is
 * over, a step that never ran is skipped, with the reason. A branch that was
 * not taken, and whatever only it leads to, is skipped whatever else is known
 * about its steps (a dry run leaves some of them out).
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
  const taken = new Map<string, string>();
  for (const result of run.steps) {
    const branch = isRecord(result.output) ? result.output.branch : undefined;
    const step = doc.steps.find((s) => s.id === result.id);
    if (result.status === "succeeded" && isCondition(step) && typeof branch === "string") {
      taken.set(result.id, branch);
    }
  }
  const untaken = new Set<string>();
  for (const id of taken.size ? order : []) {
    const step = doc.steps.find((s) => s.id === id)!;
    const status = results.get(id)?.status;
    if (status !== undefined && status !== "skipped") continue;
    const offBranch =
      !!step.branch && taken.has(step.branch.of) && taken.get(step.branch.of) !== step.branch.name;
    if (offBranch || (step.needs.length > 0 && step.needs.every((n) => untaken.has(n)))) {
      untaken.add(id);
    }
  }
  for (const id of [...order, ...cyclic]) {
    const result = results.get(id);
    const step = doc.steps.find((s) => s.id === id)!;
    if (untaken.has(id)) {
      overlay[id] = {
        status: "skipped",
        durationMs: null,
        reason: "Skipped: its branch was not taken.",
      };
    } else if (result) {
      // A dry run reports a delay it did not wait as succeeded, marked simulated.
      const simulated =
        result.status === "succeeded" && isRecord(result.output) && result.output.simulated === true;
      overlay[id] = {
        status: simulated ? "simulated" : result.status,
        durationMs: durationMs(result.started_at, result.finished_at),
        output: result.output,
        error: result.error,
        ...(simulated ? { reason: "Simulated: the test did not wait." } : {}),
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
      const ready = run.status !== "queued" && step.needs.every((n) => results.has(n));
      overlay[id] = { status: ready ? "running" : "queued", durationMs: null };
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

/** Whether a node recedes on the canvas while a run is shown: not taken, or not reached yet. */
export function isDimmed(state: Pick<NodeRunState, "status"> | undefined): boolean {
  return !!state && ["skipped", "queued", "cancelled"].includes(state.status);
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
