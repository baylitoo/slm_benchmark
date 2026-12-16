"use client";

import "@xyflow/react/dist/base.css";
import { createPortal } from "react-dom";
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  EdgeLabelRenderer,
  Handle,
  Position,
  ReactFlow,
  ReactFlowProvider,
  applyNodeChanges,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeChange,
  type NodeProps,
  type OnConnectEnd,
} from "@xyflow/react";
import { FileText, LayoutGrid, Maximize, Minus, Plus, RotateCw, Undo2, X } from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type DragEvent,
} from "react";
import type { StepKindInfo, WorkflowStepKind } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Checkbox } from "../../ui";
import {
  BRANCH_ROW_H,
  START,
  addNote,
  branchNames,
  branchOffset,
  branchesOf,
  canvasLayout,
  connect,
  edgesOf,
  isCondition,
  isDimmed,
  isNoteId,
  startHeight,
  stepHeight,
  stepPath,
  titleOf,
  triggerSample,
  wouldCreateCycle,
  type AddStepOptions,
  type BuilderDoc,
  type BuilderStep,
  type EdgeRoute,
  type NodeRunState,
  type NodeRunStatus,
  type NoteItem,
  type Problem,
  type XY,
} from "./graph";
import type { Commit } from "./Inspector";
import { MANUAL_TRIGGER, StartIcon, TRIGGER_TONE, triggerKind, type TriggerInfo } from "./kinds";
import { QuickAdd, STEP_DRAG_TYPE } from "./Palette";
import { NODE_H, NODE_W, NodeHeader, ProblemMark, StepCard } from "./StepCard";

const GRID = 16;
/** Handle id of a condition's branch row, and of its header for a step on no branch. */
const branchHandle = (name: string) => `b:${name}`;
const LOOSE_HANDLE = "any";

interface QuickAddTarget {
  at: XY;
  after?: string;
  branch?: string;
  onEdge?: { source: string; target: string };
}

interface CanvasActions {
  /** Nothing on the canvas can be changed (a proposal is being previewed). */
  readOnly: boolean;
  rename: (from: string, to: string) => void;
  quickAdd: (target: QuickAddTarget) => void;
  editCondition: (stepId: string) => void;
  setNote: (id: string, text: string) => void;
  removeNote: (id: string) => void;
}

const ActionsContext = createContext<CanvasActions | null>(null);
/** Id of the edge under the pointer: its insert button shows only then. */
const HoveredEdgeContext = createContext<string | null>(null);

type StepNodeData = {
  step: BuilderStep;
  info: StepKindInfo | undefined;
  title: string;
  height: number;
  errors: number;
  warnings: number;
  run?: NodeRunState;
  /** A condition with a step that waits for it on no branch. */
  loose?: boolean;
};
type StartNodeData = {
  title: string;
  trigger: TriggerInfo;
  sample: string;
  height: number;
  errors: number;
  status?: NodeRunStatus;
  /** Nothing follows yet: keep the "+" in sight. */
  empty: boolean;
};
type NoteNodeData = { note: NoteItem };

function AddAfterButton({
  nodeId,
  name,
  branch,
  pinned,
}: {
  nodeId: string;
  name: string;
  branch?: string;
  pinned?: boolean;
}) {
  const actions = useContext(ActionsContext);
  const { t } = useI18n();
  if (actions?.readOnly) return null;
  return (
    <button
      type="button"
      aria-label={
        branch === undefined
          ? t("Add a step after {step}", { step: name })
          : t("Add a step on branch {branch} of {step}", { branch, step: name })
      }
      title={t("Add a step")}
      onClick={(e) => {
        e.stopPropagation();
        const box = e.currentTarget.getBoundingClientRect();
        actions?.quickAdd({ at: { x: box.right + 8, y: box.top - 8 }, after: nodeId, branch });
      }}
      className={cn(
        "wf-node wf-muted nodrag nopan absolute -right-7 top-1/2 z-10 grid h-[18px] w-[18px] -translate-y-1/2 place-items-center !rounded-[5px] transition-opacity hover:!text-accent focus-visible:opacity-100",
        pinned
          ? "opacity-100"
          : branch === undefined
            ? "opacity-0 group-hover/node:opacity-100"
            : "opacity-0 group-hover/row:opacity-100",
      )}
    >
      <Plus className="h-2.5 w-2.5" />
    </button>
  );
}

function StepNode({ id, data, selected }: NodeProps<Node<StepNodeData>>) {
  const actions = useContext(ActionsContext);
  const condition = isCondition(data.step);
  const expressions = new Map(branchesOf(data.step).map((b) => [b.name.trim(), b.when]));
  return (
    <div className={cn("group/node relative", isDimmed(data.run) && "wf-dimmed")}>
      <Handle type="target" position={Position.Left} className="wf-handle" />
      <StepCard
        recede={false}
        step={data.step}
        info={data.info}
        title={data.title}
        height={data.height}
        selected={selected}
        errorCount={data.errors}
        warningCount={data.warnings}
        run={data.run}
        onRename={actions?.readOnly ? undefined : (next) => actions?.rename(id, next)}
      >
        {condition && (
          <ul className="wf-divider flex flex-col py-[5px]" aria-label={data.title}>
            {branchNames(data.step).map((name, index) => (
              <li
                key={`${index}:${name}`}
                data-testid={`branch-${id}-${name}`}
                title={expressions.get(name) ?? undefined}
                style={{ height: BRANCH_ROW_H }}
                className="group/row wf-muted relative flex items-center justify-end pr-3 text-[11px]"
              >
                <span className="truncate pl-3">{name}</span>
                <Handle
                  type="source"
                  id={branchHandle(name)}
                  position={Position.Right}
                  className="wf-handle"
                />
                <AddAfterButton nodeId={id} name={id} branch={name} />
              </li>
            ))}
          </ul>
        )}
      </StepCard>
      {condition ? (
        data.loose && (
          <Handle
            type="source"
            id={LOOSE_HANDLE}
            position={Position.Right}
            className="wf-handle"
            style={{ top: NODE_H / 2 }}
            isConnectableStart={false}
          />
        )
      ) : (
        <>
          <Handle type="source" position={Position.Right} className="wf-handle" />
          <AddAfterButton nodeId={id} name={id} pinned={selected} />
        </>
      )}
    </div>
  );
}

/** Start, drawn as what it is: the trigger, with a sample of what it receives. */
function StartNode({ data, selected }: NodeProps<Node<StartNodeData>>) {
  const { t } = useI18n();
  const kind = triggerKind(data.trigger.kind);
  const title = data.title === "Start" ? (data.trigger.name ?? t("Start")) : data.title;
  return (
    <div className="group/node relative">
      <div
        data-testid="node-start"
        data-selected={selected || undefined}
        data-trigger={data.trigger.kind}
        style={{ width: NODE_W, height: data.height }}
        className="wf-node relative flex flex-col text-left"
      >
        <NodeHeader
          icon={StartIcon}
          tone={TRIGGER_TONE}
          name={title}
          kind={
            data.trigger.others
              ? t("{kind} +{count}", { kind: t(kind.label), count: data.trigger.others })
              : t(kind.label)
          }
          status={data.status}
        />
        {data.sample && (
          <div className="wf-divider px-3 py-2">
            <p
              data-testid="trigger-sample"
              className="wf-chip truncate px-2 font-mono text-[11px] leading-5"
            >
              {data.sample}
            </p>
          </div>
        )}
        <ProblemMark errors={data.errors} warnings={0} />
      </div>
      <Handle type="source" position={Position.Right} className="wf-handle" />
      <AddAfterButton nodeId={START} name={t("Start")} pinned={selected || data.empty} />
    </div>
  );
}

function NoteNode({ id, data, selected }: NodeProps<Node<NoteNodeData>>) {
  const actions = useContext(ActionsContext);
  const { t } = useI18n();
  return (
    <div
      style={{
        width: data.note.w,
        height: data.note.h,
        backgroundColor: "rgb(var(--wf-amber) / 0.1)",
        borderColor: selected ? "rgb(var(--accent))" : "rgb(var(--wf-amber) / 0.4)",
        color: "rgb(var(--wf-text))",
      }}
      className="flex flex-col rounded-[8px] border"
    >
      <div className="flex h-5 items-center justify-end px-1">
        <button
          type="button"
          aria-label={t("Delete note")}
          onClick={() => actions?.removeNote(id)}
          className="wf-muted nodrag grid h-4 w-4 place-items-center"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      <textarea
        value={data.note.text}
        aria-label={t("Note")}
        placeholder={t("Write a note…")}
        onChange={(e) => actions?.setNote(id, e.target.value)}
        className="nodrag nowheel min-h-0 flex-1 resize-none bg-transparent px-2 pb-2 text-xs leading-4 focus:outline-none"
      />
    </div>
  );
}

type FlowEdgeData = {
  route?: EdgeRoute;
  when?: string;
  conditional?: boolean;
  /** Shift of the crossing run, so sibling branch edges do not overlap. */
  bend?: number;
  dimmed?: boolean;
};

/** A thin orthogonal link with rounded corners. */
function FlowEdge({
  id,
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  data,
  selected,
}: EdgeProps<Edge<FlowEdgeData>>) {
  const actions = useContext(ActionsContext);
  const hovered = useContext(HoveredEdgeContext) === id;
  const { t } = useI18n();
  const route = data?.route;
  const { d, mid } = stepPath(
    { x: sourceX, y: sourceY },
    { x: targetX, y: targetY },
    route,
    true,
    { bend: data?.bend },
  );
  const lane = route?.waypoints[0];
  const plus = lane ? { x: (lane.in.x + lane.out.x) / 2, y: lane.in.y } : mid;
  const when = data?.when;
  return (
    <>
      <BaseEdge
        path={d}
        interactionWidth={24}
        style={{
          stroke: selected ? "rgb(var(--accent))" : "rgb(var(--wf-edge))",
          strokeWidth: selected ? 1.75 : 1.25,
          strokeDasharray: data?.conditional ? "5 4" : undefined,
          opacity: data?.dimmed ? 0.38 : 1,
          fill: "none",
        }}
      />
      <EdgeLabelRenderer>
        <button
          type="button"
          hidden={actions?.readOnly}
          aria-label={t("Insert a step between {source} and {target}", {
            source: source === START ? t("Start") : source,
            target,
          })}
          title={t("Insert a step here")}
          onClick={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            actions?.quickAdd({ at: { x: box.right + 6, y: box.top }, onEdge: { source, target } });
          }}
          style={{ transform: `translate(-50%, -50%) translate(${plus.x}px, ${plus.y}px)` }}
          className={cn(
            "wf-node wf-muted nodrag nopan pointer-events-auto absolute grid h-[18px] w-[18px] place-items-center !rounded-[5px] transition-opacity hover:!text-accent hover:opacity-100 focus-visible:opacity-100",
            hovered || selected ? "opacity-100" : "opacity-0",
          )}
        >
          <Plus className="h-2.5 w-2.5" />
        </button>
        {when && (
          <button
            type="button"
            title={t("Edit the condition")}
            onClick={() => actions?.editCondition(target)}
            style={{
              transform: `translate(-100%, -50%) translate(${targetX - 12}px, ${targetY}px)`,
              opacity: data?.dimmed ? 0.38 : 1,
            }}
            className="wf-node wf-muted nodrag nopan pointer-events-auto absolute max-w-[160px] truncate !rounded-[5px] px-1.5 py-0.5 font-mono text-[10px]"
          >
            {t("if")} {when}
          </button>
        )}
      </EdgeLabelRenderer>
    </>
  );
}

const NODE_TYPES = { step: StepNode, start: StartNode, note: NoteNode };
const EDGE_TYPES = { flow: FlowEdge };

const THEME = {
  "--xy-background-color": "rgb(var(--wf-canvas))",
  "--xy-background-pattern-color": "rgb(var(--wf-dot))",
  "--xy-edge-stroke": "rgb(var(--wf-edge))",
  "--xy-edge-stroke-selected": "rgb(var(--accent))",
  "--xy-connectionline-stroke": "rgb(var(--accent))",
  "--xy-connectionline-stroke-width": "1.25",
  "--xy-handle-background-color": "rgb(var(--wf-handle))",
  "--xy-selection-background-color": "rgb(var(--accent) / 0.08)",
  "--xy-selection-border": "1px dashed rgb(var(--accent))",
  "--xy-attribution-background-color": "transparent",
  "--xy-node-color": "rgb(var(--wf-text))",
} as CSSProperties;

function ToolButton({
  label,
  onClick,
  disabled,
  pressed,
  children,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  pressed?: boolean;
  children: React.ReactNode;
}) {
  const { t } = useI18n();
  return (
    <button
      type="button"
      aria-label={t(label)}
      title={t(label)}
      aria-pressed={pressed}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

export interface CanvasProps {
  doc: BuilderDoc;
  catalog: StepKindInfo[];
  problems: Problem[];
  overlay: Record<string, NodeRunState> | null;
  /** Selected node ids (steps, START, notes). */
  selection: string[];
  selectedEdge: string | null;
  onSelect: (nodes: string[], edge: string | null) => void;
  commit: Commit;
  onAddStep: (kind: WorkflowStepKind, options: AddStepOptions) => void;
  onRename: (from: string, to: string) => void;
  onEditCondition: (stepId: string) => void;
  onUndo: () => void;
  onRedo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  /** Bring a node into view; the tick lets the same node be focused again. */
  focusNode?: { id: string; tick: number } | null;
  /** What starts the workflow; a manual start when absent. */
  trigger?: TriggerInfo;
  /** Show the graph without letting it be edited: no drag, link, add, rename or delete. */
  readOnly?: boolean;
  /** Where the edit toolbar renders (the editor header); over the canvas when absent. */
  toolbarHost?: HTMLElement | null;
}

type AnyNode = Node<StepNodeData> | Node<StartNodeData> | Node<NoteNodeData>;

function CanvasInner({
  doc,
  catalog,
  problems,
  overlay,
  selection,
  selectedEdge,
  onSelect,
  commit,
  onAddStep,
  onRename,
  onEditCondition,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  focusNode,
  trigger = MANUAL_TRIGGER,
  readOnly = false,
  toolbarHost = null,
}: CanvasProps) {
  const { t } = useI18n();
  const flow = useReactFlow();
  const [quickAdd, setQuickAdd] = useState<QuickAddTarget | null>(null);
  const [hoveredEdge, setHoveredEdge] = useState<string | null>(null);
  const docRef = useRef(doc);
  docRef.current = doc;

  const layout = useMemo(() => canvasLayout(doc), [doc.steps, doc.inputs]);
  const manual = Object.keys(doc.positions).length > 0;
  const graphEdges = useMemo(() => edgesOf(doc.steps), [doc.steps]);

  const effective = useCallback(
    (id: string): XY =>
      doc.positions[id] ?? (id === START ? layout.start : (layout.nodes[id] ?? { x: 0, y: 0 })),
    [doc.positions, layout],
  );

  /** A condition's branches that still exist; an edge on any other leaves its header. */
  const handleOf = useCallback(
    (source: string, branch: string | undefined): string | undefined => {
      const step = doc.steps.find((s) => s.id === source);
      if (!step || !isCondition(step)) return undefined;
      return branch !== undefined && branchNames(step).includes(branch)
        ? branchHandle(branch)
        : LOOSE_HANDLE;
    },
    [doc.steps],
  );

  const desired = useMemo<AnyNode[]>(() => {
    const count = (id: string, level: Problem["level"]) =>
      problems.filter((p) => p.nodeId === id && p.level === level).length;
    const start: Node<StartNodeData> = {
      id: START,
      type: "start",
      position: doc.positions[START] ?? layout.start,
      data: {
        title: titleOf(doc, START),
        trigger,
        sample: triggerSample(doc),
        height: startHeight(doc),
        errors: count(START, "error"),
        status: overlay ? "succeeded" : undefined,
        empty: doc.steps.length === 0,
      },
      deletable: false,
    };
    const steps: Node<StepNodeData>[] = doc.steps.map((step) => ({
      id: step.id,
      type: "step",
      position: doc.positions[step.id] ?? layout.nodes[step.id] ?? { x: 0, y: 0 },
      data: {
        step,
        info: catalog.find((c) => c.kind === step.kind),
        title: titleOf(doc, step.id),
        height: stepHeight(step),
        errors: count(step.id, "error"),
        warnings: count(step.id, "warning"),
        run: overlay?.[step.id],
        loose: graphEdges.some(
          (e) => e.source === step.id && handleOf(e.source, e.branch) === LOOSE_HANDLE,
        ),
      },
    }));
    const notes: Node<NoteNodeData>[] = doc.notes.map((note) => ({
      id: note.id,
      type: "note",
      position: { x: note.x, y: note.y },
      data: { note },
      zIndex: -1,
    }));
    return [start, ...steps, ...notes];
  }, [doc, layout, catalog, problems, overlay, trigger, graphEdges, handleOf]);

  const [nodes, setNodes] = useState<AnyNode[]>(desired);
  useEffect(() => {
    setNodes((previous) => {
      const byId = new Map(previous.map((n) => [n.id, n]));
      return desired.map((node) => {
        const old = byId.get(node.id);
        const selected = selection.includes(node.id);
        return old && old.type === node.type
          ? ({ ...old, position: node.position, data: node.data, selected } as AnyNode)
          : { ...node, selected };
      });
    });
  }, [desired, selection]);

  const edges = useMemo<Edge<FlowEdgeData>[]>(() => {
    const byId = new Map(doc.steps.map((s) => [s.id, s]));
    const centre = (id: string) =>
      effective(id).y + (id === START ? startHeight(doc) : stepHeight(byId.get(id)!)) / 2;
    // Branch edges leaving one condition the same way turn one after the
    // other, the row nearest the target side last, so they never cross.
    const bends = new Map<string, number>();
    for (const step of doc.steps.filter(isCondition)) {
      const out = graphEdges
        .filter((e) => e.source === step.id)
        .map((e) => {
          const from = effective(step.id).y + (branchOffset(step, e.branch) ?? NODE_H / 2);
          const to = centre(e.target);
          return { id: e.id, from, up: to < from - 0.5, flat: Math.abs(to - from) <= 0.5 };
        })
        .filter((e) => !e.flat);
      // Links leaving one row share their run; rows are told apart.
      for (const up of [true, false]) {
        const group = out.filter((e) => e.up === up);
        const rows = [...new Set(group.map((e) => e.from))].sort((a, b) => (up ? a - b : b - a));
        for (const e of group) {
          bends.set(e.id, (rows.indexOf(e.from) - (rows.length - 1) / 2) * 12);
        }
      }
    }
    const labelled = new Set<string>();
    return graphEdges.map((edge) => {
      const target = byId.get(edge.target);
      const when = target?.when.trim() && !labelled.has(edge.target) ? target.when.trim() : undefined;
      if (when) labelled.add(edge.target);
      return {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        sourceHandle: handleOf(edge.source, edge.branch),
        type: "flow",
        selected: edge.id === selectedEdge,
        deletable: edge.source !== START,
        data: {
          route: manual ? undefined : layout.routes[edge.id],
          when,
          conditional: !!target?.when.trim(),
          bend: bends.get(edge.id),
          dimmed:
            isDimmed(overlay?.[edge.target]) ||
            (edge.source !== START && isDimmed(overlay?.[edge.source])),
        },
      };
    });
  }, [doc, graphEdges, layout, manual, selectedEdge, overlay, effective, handleOf]);

  const onNodesChange = useCallback(
    (changes: NodeChange<AnyNode>[]) => {
      setNodes((current) => applyNodeChanges(changes, current));
      const picked = changes.filter((c) => c.type === "select");
      if (picked.length) {
        const next = new Set(selection);
        for (const change of picked) {
          if (change.type !== "select") continue;
          if (change.selected) next.add(change.id);
          else next.delete(change.id);
        }
        const ids = [...next];
        if (ids.length !== selection.length || ids.some((id) => !selection.includes(id))) {
          onSelect(ids, ids.length ? null : selectedEdge);
        }
      }
    },
    [selection, selectedEdge, onSelect],
  );

  const actions = useMemo<CanvasActions>(
    () => ({
      readOnly,
      rename: onRename,
      quickAdd: setQuickAdd,
      editCondition: onEditCondition,
      setNote: (id, text) => {
        const current = docRef.current;
        commit(
          { ...current, notes: current.notes.map((n) => (n.id === id ? { ...n, text } : n)) },
          `note:${id}`,
        );
      },
      removeNote: (id) => {
        const current = docRef.current;
        commit({ ...current, notes: current.notes.filter((n) => n.id !== id) });
      },
    }),
    [onRename, onEditCondition, commit, readOnly],
  );

  function pinAll(): Record<string, XY> {
    return Object.fromEntries([START, ...doc.steps.map((s) => s.id)].map((id) => [id, effective(id)]));
  }

  const branchOfHandle = (handle: string | null | undefined) =>
    handle?.startsWith("b:") ? handle.slice(2) : undefined;

  const onConnect = useCallback(
    (connection: Connection) => {
      if (connection.source && connection.target) {
        commit(
          connect(
            docRef.current,
            connection.source,
            connection.target,
            branchOfHandle(connection.sourceHandle),
          ),
        );
      }
    },
    [commit],
  );

  const onConnectEnd = useCallback<OnConnectEnd>((event, state) => {
    if (state.toNode || !state.fromNode || state.fromHandle?.type !== "source") return;
    const point = "changedTouches" in event ? event.changedTouches[0] : event;
    setQuickAdd({
      at: { x: point.clientX, y: point.clientY },
      after: state.fromNode.id,
      branch: branchOfHandle(state.fromHandle.id),
    });
  }, []);

  function onDrop(event: DragEvent) {
    const kind = event.dataTransfer.getData(STEP_DRAG_TYPE) as WorkflowStepKind;
    if (!kind || readOnly) return;
    event.preventDefault();
    const hit =
      typeof document.elementsFromPoint === "function"
        ? document
            .elementsFromPoint(event.clientX, event.clientY)
            .map((el) => el.closest(".react-flow__edge"))
            .find((el): el is Element => el !== null)
        : undefined;
    const edge = hit ? graphEdges.find((e) => e.id === hit.getAttribute("data-id")) : null;
    if (edge) {
      onAddStep(kind, { onEdge: { source: edge.source, target: edge.target } });
      return;
    }
    const at = flow.screenToFlowPosition({ x: event.clientX, y: event.clientY });
    onAddStep(kind, {
      after: START,
      position: {
        x: Math.round((at.x - NODE_W / 2) / GRID) * GRID,
        y: Math.round((at.y - NODE_H / 2) / GRID) * GRID,
      },
    });
  }

  useEffect(() => {
    if (!focusNode) return;
    const node = flow.getNode(focusNode.id);
    if (node) void flow.fitView({ nodes: [{ id: node.id }], minZoom: 0.6, maxZoom: 1, duration: 200 });
    // Focus follows the tick only: the node list changes on every edit.
  }, [focusNode?.tick]);

  const wrapper = useRef<HTMLDivElement>(null);
  const desiredRef = useRef(desired);
  desiredRef.current = desired;
  /**
   * Shows the whole graph when it fits at a readable zoom; otherwise keeps the
   * zoom readable and anchors the view on Start, the rest being a pan away.
   */
  const fit = useCallback(
    (duration = 200) => {
      const box = wrapper.current?.getBoundingClientRect();
      const placed = desiredRef.current;
      if (!box || box.width === 0 || placed.length === 0) return;
      const sizeOf = (node: AnyNode) =>
        node.type === "note"
          ? { w: (node.data as NoteNodeData).note.w, h: (node.data as NoteNodeData).note.h }
          : { w: NODE_W, h: (node.data as StepNodeData | StartNodeData).height };
      const left = Math.min(...placed.map((n) => n.position.x));
      const top = Math.min(...placed.map((n) => n.position.y));
      const right = Math.max(...placed.map((n) => n.position.x + sizeOf(n).w));
      const bottom = Math.max(...placed.map((n) => n.position.y + sizeOf(n).h));
      const pad = 72;
      const zoom = Math.min(
        1,
        Math.max(
          0.6,
          Math.min(
            (box.width - pad * 2) / Math.max(1, right - left),
            (box.height - pad * 2) / Math.max(1, bottom - top),
          ),
        ),
      );
      const wide = (right - left) * zoom > box.width - pad * 2;
      const tall = (bottom - top) * zoom > box.height - pad * 2;
      void flow.setViewport(
        {
          x: wide ? pad - left * zoom : (box.width - (right - left) * zoom) / 2 - left * zoom,
          y: tall ? pad + 40 - top * zoom : (box.height - (bottom - top) * zoom) / 2 - top * zoom,
          zoom,
        },
        { duration },
      );
    },
    [flow],
  );

  const structure = doc.steps
    .map((s) => `${s.id}<${s.needs.join(",")}@${s.branch?.name ?? ""}#${stepHeight(s)}`)
    .join("|");
  const fitted = useRef(false);
  useEffect(() => {
    if (!doc.autoLayout || manual) return;
    const handle = window.setTimeout(() => {
      fit(fitted.current ? 200 : 0);
      fitted.current = true;
    }, 30);
    return () => window.clearTimeout(handle);
  }, [structure, doc.autoLayout, manual, fit]);

  const editToolbar = (
    <div
      role="toolbar"
      aria-label={t("Edit")}
      hidden={readOnly}
      className={cn(
        "wf-controls items-center",
        !toolbarHost && "absolute left-3 top-3 z-10",
        readOnly && "!hidden",
      )}
    >
      <ToolButton label="Undo" onClick={onUndo} disabled={!canUndo}>
        <Undo2 className="h-3.5 w-3.5" />
      </ToolButton>
      <ToolButton label="Redo" onClick={onRedo} disabled={!canRedo}>
        <RotateCw className="h-3.5 w-3.5" />
      </ToolButton>
      <ToolButton
        label="Tidy up"
        onClick={() => {
          commit({ ...doc, positions: {} });
          window.setTimeout(() => fit(), 30);
        }}
      >
        <LayoutGrid className="h-3.5 w-3.5" />
      </ToolButton>
      <ToolButton
        label="Add a sticky note"
        onClick={() => {
          const at = flow.screenToFlowPosition({ x: 360, y: 220 });
          commit(addNote(doc, { x: Math.round(at.x), y: Math.round(at.y) }).doc);
        }}
      >
        <FileText className="h-3.5 w-3.5" />
      </ToolButton>
      <Checkbox
        label="Auto layout"
        checked={doc.autoLayout}
        onChange={(e) =>
          commit({
            ...doc,
            autoLayout: e.target.checked,
            positions: e.target.checked ? {} : pinAll(),
          })
        }
        className="wf-muted px-2 text-xs"
      />
    </div>
  );

  return (
    <ActionsContext.Provider value={actions}>
      <HoveredEdgeContext.Provider value={hoveredEdge}>
        <div
          ref={wrapper}
          className="workflow-canvas wf-surface relative h-full min-h-0 flex-1"
          style={THEME}
          onDragOver={(e) => {
            if (e.dataTransfer.types.includes(STEP_DRAG_TYPE)) {
              e.preventDefault();
              e.dataTransfer.dropEffect = "copy";
            }
          }}
          onDrop={onDrop}
        >
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={NODE_TYPES}
            edgeTypes={EDGE_TYPES}
            proOptions={{ hideAttribution: true }}
            onNodesChange={onNodesChange}
            onEdgesChange={(changes) => {
              for (const change of changes) {
                if (change.type === "select") {
                  if (change.selected) onSelect([], change.id);
                  else if (change.id === selectedEdge) onSelect(selection, null);
                }
              }
            }}
            onConnect={onConnect}
            onConnectEnd={onConnectEnd}
            isValidConnection={(c) =>
              c.source !== c.target &&
              c.target !== START &&
              !isNoteId(c.target) &&
              (c.source === START || !wouldCreateCycle(doc.steps, c.source, c.target))
            }
            onNodeDragStop={(_, __, dragged) => {
              const current = docRef.current;
              const positions = { ...current.positions };
              let notes = current.notes;
              for (const node of dragged) {
                const at = { x: Math.round(node.position.x), y: Math.round(node.position.y) };
                if (isNoteId(node.id)) {
                  notes = notes.map((n) => (n.id === node.id ? { ...n, ...at } : n));
                } else {
                  positions[node.id] = at;
                }
              }
              commit({ ...current, positions, notes });
            }}
            nodesDraggable={!readOnly}
            nodesConnectable={!readOnly}
            onPaneClick={() => onSelect([], null)}
            onEdgeMouseEnter={(_, edge) => setHoveredEdge(edge.id)}
            onEdgeMouseLeave={() => setHoveredEdge(null)}
            snapToGrid
            snapGrid={[GRID, GRID]}
            minZoom={0.2}
            maxZoom={1.75}
            deleteKeyCode={null}
            selectionKeyCode="Shift"
            multiSelectionKeyCode={["Meta", "Control", "Shift"]}
            onInit={() => fit(0)}
            aria-label={t("Workflow canvas")}
          >
            <Background variant={BackgroundVariant.Dots} gap={GRID} size={1} />
          </ReactFlow>

          {toolbarHost ? createPortal(editToolbar, toolbarHost) : editToolbar}

          <div
            role="toolbar"
            aria-label={t("Zoom")}
            className="wf-controls absolute bottom-3 left-3 z-10"
          >
            <ToolButton label="Zoom in" onClick={() => void flow.zoomIn({ duration: 150 })}>
              <Plus className="h-3.5 w-3.5" />
            </ToolButton>
            <ToolButton label="Zoom out" onClick={() => void flow.zoomOut({ duration: 150 })}>
              <Minus className="h-3.5 w-3.5" />
            </ToolButton>
            <ToolButton label="Fit to view" onClick={() => fit()}>
              <Maximize className="h-3.5 w-3.5" />
            </ToolButton>
          </div>

          {doc.steps.length === 0 && (
            <div className="pointer-events-none absolute inset-x-0 bottom-14 z-10 flex justify-center">
              <p className="wf-node wf-muted px-3 py-2 text-xs">
                {t("Click + on Start, or drag a step from the left, to add the first step.")}
              </p>
            </div>
          )}

          {quickAdd && (
            <QuickAdd
              catalog={catalog}
              at={quickAdd.at}
              onClose={() => setQuickAdd(null)}
              onPick={(kind) => {
                onAddStep(kind, {
                  after: quickAdd.after,
                  onEdge: quickAdd.onEdge,
                  branch: quickAdd.branch,
                });
                setQuickAdd(null);
              }}
            />
          )}
        </div>
      </HoveredEdgeContext.Provider>
    </ActionsContext.Provider>
  );
}

/** The drag-and-drop canvas: the trigger, steps, sticky notes and the links between them. */
export function Canvas(props: CanvasProps) {
  return (
    <ReactFlowProvider>
      <CanvasInner {...props} />
    </ReactFlowProvider>
  );
}
