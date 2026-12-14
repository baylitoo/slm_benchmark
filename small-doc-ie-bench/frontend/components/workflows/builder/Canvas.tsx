"use client";

import "@xyflow/react/dist/base.css";
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  EdgeLabelRenderer,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  applyNodeChanges,
  getBezierPath,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeChange,
  type NodeProps,
  type OnConnectEnd,
} from "@xyflow/react";
import {
  FileText,
  LayoutGrid,
  Minus,
  Plus,
  RotateCw,
  ScanSearch,
  Undo2,
  X,
} from "lucide-react";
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
import { Badge, Checkbox } from "../../ui";
import {
  START,
  addNote,
  connect,
  edgePath,
  edgesOf,
  isNoteId,
  layoutGraph,
  wouldCreateCycle,
  type AddStepOptions,
  type BuilderDoc,
  type BuilderStep,
  type EdgeRoute,
  type NodeRunState,
  type NoteItem,
  type Problem,
  type XY,
} from "./graph";
import type { Commit } from "./Inspector";
import { StartIcon } from "./kinds";
import { QuickAdd, STEP_DRAG_TYPE } from "./Palette";
import { NODE_H, NODE_W, StepCard } from "./StepCard";

const START_W = 176;
const START_H = 64;
const GRID = 16;

interface QuickAddTarget {
  at: XY;
  after?: string;
  onEdge?: { source: string; target: string };
}

interface CanvasActions {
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
  errors: number;
  warnings: number;
  run?: NodeRunState;
};
type StartNodeData = { inputs: string[]; errors: number };
type NoteNodeData = { note: NoteItem };

const HANDLE =
  "!h-2.5 !w-2.5 !rounded-full !border !border-solid !border-muted-foreground !bg-card";

function AddAfterButton({ nodeId }: { nodeId: string }) {
  const actions = useContext(ActionsContext);
  const { t } = useI18n();
  return (
    <button
      type="button"
      aria-label={t("Add a step after {step}", {
        step: nodeId === START ? t("Start") : nodeId,
      })}
      title={t("Add a step")}
      onClick={(e) => {
        e.stopPropagation();
        const box = e.currentTarget.getBoundingClientRect();
        actions?.quickAdd({ at: { x: box.right + 8, y: box.top - 8 }, after: nodeId });
      }}
      className="nodrag nopan absolute -right-8 top-1/2 grid h-5 w-5 -translate-y-1/2 place-items-center rounded border border-border bg-card text-muted-foreground transition hover:border-accent hover:text-accent"
    >
      <Plus className="h-3 w-3" />
    </button>
  );
}

function StepNode({ id, data, selected }: NodeProps<Node<StepNodeData>>) {
  const actions = useContext(ActionsContext);
  return (
    <div className="relative">
      <Handle type="target" position={Position.Left} className={HANDLE} />
      <StepCard
        step={data.step}
        info={data.info}
        selected={selected}
        errorCount={data.errors}
        warningCount={data.warnings}
        run={data.run}
        onRename={(next) => actions?.rename(id, next)}
      />
      <Handle type="source" position={Position.Right} className={HANDLE} />
      <AddAfterButton nodeId={id} />
    </div>
  );
}

function StartNode({ data, selected }: NodeProps<Node<StartNodeData>>) {
  const { t } = useI18n();
  return (
    <div className="relative">
      <div
        data-testid="node-start"
        style={{ width: START_W, height: START_H }}
        className={cn(
          "flex flex-col justify-center gap-0.5 rounded border bg-card px-3 shadow-card",
          selected ? "border-accent ring-1 ring-accent" : "border-border",
        )}
      >
        <div className="flex items-center gap-2">
          <StartIcon className="h-4 w-4 text-accent" />
          <span className="text-xs font-semibold text-foreground">{t("Start")}</span>
          {data.errors > 0 && <Badge tone="err" className="ml-auto px-1.5">{data.errors}</Badge>}
        </div>
        <p className="truncate font-mono text-[11px] text-muted-foreground">
          {data.inputs.length ? data.inputs.join(", ") : t("No input declared")}
        </p>
      </div>
      <Handle type="source" position={Position.Right} className={HANDLE} />
      <AddAfterButton nodeId={START} />
    </div>
  );
}

function NoteNode({ id, data, selected }: NodeProps<Node<NoteNodeData>>) {
  const actions = useContext(ActionsContext);
  const { t } = useI18n();
  return (
    <div
      style={{ width: data.note.w, height: data.note.h }}
      className={cn(
        "flex flex-col rounded border bg-amber-500/10",
        selected ? "border-accent" : "border-amber-500/40",
      )}
    >
      <div className="flex h-5 items-center justify-end px-1">
        <button
          type="button"
          aria-label={t("Delete note")}
          onClick={() => actions?.removeNote(id)}
          className="nodrag grid h-4 w-4 place-items-center text-muted-foreground hover:text-foreground"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      <textarea
        value={data.note.text}
        aria-label={t("Note")}
        placeholder={t("Write a note…")}
        onChange={(e) => actions?.setNote(id, e.target.value)}
        className="nodrag nowheel min-h-0 flex-1 resize-none bg-transparent px-2 pb-2 text-xs leading-4 text-foreground placeholder:text-muted-foreground focus:outline-none"
      />
    </div>
  );
}

type FlowEdgeData = { route?: EdgeRoute; when?: string; conditional?: boolean };

function FlowEdge({
  id,
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  selected,
  markerEnd,
}: EdgeProps<Edge<FlowEdgeData>>) {
  const actions = useContext(ActionsContext);
  const hovered = useContext(HoveredEdgeContext) === id;
  const { t } = useI18n();
  const [bezier, midX, midY] = getBezierPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
  });
  const route = data?.route;
  const path = route
    ? edgePath({ x: sourceX, y: sourceY }, { x: targetX, y: targetY }, route, true)
    : bezier;
  const lane = route?.waypoints[0];
  const plus = lane
    ? { x: (lane.in.x + lane.out.x) / 2, y: lane.in.y }
    : { x: midX, y: midY };
  const when = data?.when;
  return (
    <>
      <BaseEdge
        path={path}
        markerEnd={markerEnd}
        interactionWidth={24}
        style={{
          stroke: selected ? "rgb(var(--accent))" : "rgb(var(--muted-foreground) / 0.6)",
          strokeWidth: selected ? 2 : 1.5,
          strokeDasharray: data?.conditional ? "6 4" : undefined,
        }}
      />
      <EdgeLabelRenderer>
        <button
          type="button"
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
            "nodrag nopan pointer-events-auto absolute grid h-5 w-5 place-items-center rounded border border-border bg-card text-muted-foreground transition hover:border-accent hover:text-accent hover:opacity-100 focus-visible:opacity-100",
            hovered || selected ? "opacity-100" : "opacity-0",
          )}
        >
          <Plus className="h-3 w-3" />
        </button>
        {when && (
          <button
            type="button"
            title={t("Edit the condition")}
            onClick={() => actions?.editCondition(target)}
            style={{
              transform: `translate(-100%, -50%) translate(${targetX - 14}px, ${targetY}px)`,
            }}
            className="nodrag nopan pointer-events-auto absolute max-w-[180px] truncate rounded border border-border bg-card px-1.5 py-0.5 font-mono text-[10px] text-foreground transition hover:border-accent"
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
  "--xy-background-color": "rgb(var(--background))",
  "--xy-background-pattern-color": "rgb(var(--muted-foreground) / 0.35)",
  "--xy-edge-stroke": "rgb(var(--muted-foreground) / 0.6)",
  "--xy-edge-stroke-selected": "rgb(var(--accent))",
  "--xy-connectionline-stroke": "rgb(var(--accent))",
  "--xy-connectionline-stroke-width": "1.5",
  "--xy-handle-background-color": "rgb(var(--card))",
  "--xy-minimap-background-color": "rgb(var(--card))",
  "--xy-minimap-mask-background-color": "rgb(var(--muted) / 0.75)",
  "--xy-minimap-node-background-color": "rgb(var(--muted-foreground) / 0.45)",
  "--xy-selection-background-color": "rgb(var(--accent) / 0.08)",
  "--xy-selection-border": "1px dashed rgb(var(--accent))",
  "--xy-attribution-background-color": "transparent",
  "--xy-node-color": "rgb(var(--foreground))",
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
      className={cn(
        "grid h-7 w-7 place-items-center rounded text-muted-foreground transition hover:bg-muted hover:text-foreground disabled:pointer-events-none disabled:opacity-40",
        pressed && "bg-muted text-foreground",
      )}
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
}: CanvasProps) {
  const { t } = useI18n();
  const flow = useReactFlow();
  const [quickAdd, setQuickAdd] = useState<QuickAddTarget | null>(null);
  const [hoveredEdge, setHoveredEdge] = useState<string | null>(null);
  const docRef = useRef(doc);
  docRef.current = doc;

  const layout = useMemo(
    () => layoutGraph(doc.steps, { nodeW: NODE_W, nodeH: NODE_H, startW: START_W, startH: START_H }),
    [doc.steps],
  );
  const manual = Object.keys(doc.positions).length > 0;

  const desired = useMemo<AnyNode[]>(() => {
    const count = (id: string, level: Problem["level"]) =>
      problems.filter((p) => p.nodeId === id && p.level === level).length;
    const start: Node<StartNodeData> = {
      id: START,
      type: "start",
      position: doc.positions[START] ?? layout.start,
      data: { inputs: doc.inputs.map((f) => f.name), errors: count(START, "error") },
      deletable: false,
    };
    const steps: Node<StepNodeData>[] = doc.steps.map((step) => ({
      id: step.id,
      type: "step",
      position: doc.positions[step.id] ?? layout.nodes[step.id] ?? { x: 0, y: 0 },
      data: {
        step,
        info: catalog.find((c) => c.kind === step.kind),
        errors: count(step.id, "error"),
        warnings: count(step.id, "warning"),
        run: overlay?.[step.id],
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
  }, [doc, layout, catalog, problems, overlay]);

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
    const labelled = new Set<string>();
    return edgesOf(doc.steps).map((edge) => {
      const target = doc.steps.find((s) => s.id === edge.target);
      const when = target?.when.trim() && !labelled.has(edge.target) ? target.when.trim() : undefined;
      if (when) labelled.add(edge.target);
      return {
        ...edge,
        type: "flow",
        selected: edge.id === selectedEdge,
        deletable: edge.source !== START,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 16,
          height: 16,
          color: "rgb(var(--muted-foreground) / 0.8)",
        },
        data: {
          route: manual ? undefined : layout.routes[edge.id],
          when,
          conditional: !!target?.when.trim(),
        },
      };
    });
  }, [doc.steps, layout, manual, selectedEdge]);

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
    [onRename, onEditCondition, commit],
  );

  const effective = useCallback(
    (id: string): XY =>
      doc.positions[id] ?? (id === START ? layout.start : (layout.nodes[id] ?? { x: 0, y: 0 })),
    [doc.positions, layout],
  );

  function pinAll(): Record<string, XY> {
    return Object.fromEntries([START, ...doc.steps.map((s) => s.id)].map((id) => [id, effective(id)]));
  }

  const onConnect = useCallback(
    (connection: Connection) => {
      if (connection.source && connection.target) {
        commit(connect(docRef.current, connection.source, connection.target));
      }
    },
    [commit],
  );

  const onConnectEnd = useCallback<OnConnectEnd>((event, state) => {
    if (state.toNode || !state.fromNode || state.fromHandle?.type !== "source") return;
    const point = "changedTouches" in event ? event.changedTouches[0] : event;
    setQuickAdd({ at: { x: point.clientX, y: point.clientY }, after: state.fromNode.id });
  }, []);

  function onDrop(event: DragEvent) {
    const kind = event.dataTransfer.getData(STEP_DRAG_TYPE) as WorkflowStepKind;
    if (!kind) return;
    event.preventDefault();
    const hit =
      typeof document.elementsFromPoint === "function"
        ? document
            .elementsFromPoint(event.clientX, event.clientY)
            .map((el) => el.closest(".react-flow__edge"))
            .find((el): el is Element => el !== null)
        : undefined;
    const edge = hit ? edgesOf(doc.steps).find((e) => e.id === hit.getAttribute("data-id")) : null;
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
        node.type === "start"
          ? { w: START_W, h: START_H }
          : node.type === "note"
            ? { w: (node.data as NoteNodeData).note.w, h: (node.data as NoteNodeData).note.h }
            : { w: NODE_W, h: NODE_H };
      const left = Math.min(...placed.map((n) => n.position.x));
      const top = Math.min(...placed.map((n) => n.position.y));
      const right = Math.max(...placed.map((n) => n.position.x + sizeOf(n).w));
      const bottom = Math.max(...placed.map((n) => n.position.y + sizeOf(n).h));
      const pad = 56;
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

  const structure = doc.steps.map((s) => `${s.id}<${s.needs.join(",")}`).join("|");
  const fitted = useRef(false);
  useEffect(() => {
    if (!doc.autoLayout || manual) return;
    const handle = window.setTimeout(() => {
      fit(fitted.current ? 200 : 0);
      fitted.current = true;
    }, 30);
    return () => window.clearTimeout(handle);
  }, [structure, doc.autoLayout, manual, fit]);

  return (
    <ActionsContext.Provider value={actions}>
     <HoveredEdgeContext.Provider value={hoveredEdge}>
      <div ref={wrapper} className="relative h-full min-h-0 flex-1" style={THEME} onDragOver={(e) => {
        if (e.dataTransfer.types.includes(STEP_DRAG_TYPE)) {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
        }
      }} onDrop={onDrop}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={NODE_TYPES}
          edgeTypes={EDGE_TYPES}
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
          <MiniMap pannable zoomable ariaLabel={t("Minimap")} className="!m-3 rounded border border-border" />
        </ReactFlow>

        <div className="absolute left-3 top-3 z-10 flex items-center gap-0.5 rounded border border-border bg-card p-0.5 shadow-card">
          <ToolButton label="Undo" onClick={onUndo} disabled={!canUndo}>
            <Undo2 className="h-3.5 w-3.5" />
          </ToolButton>
          <ToolButton label="Redo" onClick={onRedo} disabled={!canRedo}>
            <RotateCw className="h-3.5 w-3.5" />
          </ToolButton>
          <span className="mx-0.5 h-4 w-px bg-border" />
          <ToolButton
            label="Tidy up"
            onClick={() => {
              commit({ ...doc, positions: {} });
              window.setTimeout(() => fit(), 30);
            }}
          >
            <LayoutGrid className="h-3.5 w-3.5" />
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
            className="px-1.5"
          />
          <span className="mx-0.5 h-4 w-px bg-border" />
          <ToolButton
            label="Add a sticky note"
            onClick={() => {
              const at = flow.screenToFlowPosition({ x: 360, y: 220 });
              commit(addNote(doc, { x: Math.round(at.x), y: Math.round(at.y) }).doc);
            }}
          >
            <FileText className="h-3.5 w-3.5" />
          </ToolButton>
          <span className="mx-0.5 h-4 w-px bg-border" />
          <ToolButton label="Zoom out" onClick={() => void flow.zoomOut({ duration: 150 })}>
            <Minus className="h-3.5 w-3.5" />
          </ToolButton>
          <ToolButton label="Zoom in" onClick={() => void flow.zoomIn({ duration: 150 })}>
            <Plus className="h-3.5 w-3.5" />
          </ToolButton>
          <ToolButton
            label="Fit to view"
            onClick={() => fit()}
          >
            <ScanSearch className="h-3.5 w-3.5" />
          </ToolButton>
        </div>

        {doc.steps.length === 0 && (
          <div className="pointer-events-none absolute inset-x-0 bottom-10 z-10 flex justify-center">
            <p className="rounded border border-border bg-card px-3 py-2 text-xs text-muted-foreground shadow-card">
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
              onAddStep(kind, { after: quickAdd.after, onEdge: quickAdd.onEdge });
              setQuickAdd(null);
            }}
          />
        )}
      </div>
     </HoveredEdgeContext.Provider>
    </ActionsContext.Provider>
  );
}

/** The drag-and-drop canvas: Start, steps, sticky notes and the links between them. */
export function Canvas(props: CanvasProps) {
  return (
    <ReactFlowProvider>
      <CanvasInner {...props} />
    </ReactFlowProvider>
  );
}
