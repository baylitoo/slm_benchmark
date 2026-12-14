import type { FlowNode, UseCaseFlow } from "./use-cases";

const W = 168;
const H = 72;
const GAP_X = 40;
const GAP_Y = 28;
const V_W = 240;

type Kind = "trigger" | "step" | "connector";

function Box({ x, y, w, kind, caption, node }: { x: number; y: number; w: number; kind: Kind; caption: string; node: FlowNode }) {
  const step = kind === "step";
  const cx = x + w / 2;
  return (
    <g>
      <rect
        x={x}
        y={y}
        width={w}
        height={H}
        rx={10}
        strokeWidth={1}
        strokeDasharray={step ? undefined : "4 3"}
        className={step ? "fill-accent/5 stroke-accent/50" : "fill-card stroke-border"}
      />
      <text x={cx} y={y + 18} textAnchor="middle" className="fill-muted-foreground text-[9px] font-semibold uppercase tracking-wider">
        {caption}
      </text>
      <text x={cx} y={y + 40} textAnchor="middle" className="fill-foreground text-[13px] font-semibold">
        {node.label}
      </text>
      <text x={cx} y={y + 58} textAnchor="middle" className="fill-muted-foreground font-mono text-[10px]">
        {node.detail}
      </text>
    </g>
  );
}

function nodesOf(flow: UseCaseFlow): { kind: Kind; caption: string; node: FlowNode }[] {
  return [
    { kind: "trigger", caption: "Trigger", node: flow.trigger },
    ...flow.steps.map((node, i) => ({ kind: "step" as const, caption: `Step ${i + 1}`, node })),
    { kind: "connector", caption: "Connector", node: flow.connector },
  ];
}

export function describeFlow(flow: UseCaseFlow): string {
  const steps = flow.steps.map((s) => s.label).join(", then ");
  return `${flow.title}: triggered by ${flow.trigger.label}, then ${steps}, then sent to ${flow.connector.label}.`;
}

/** Trigger -> steps -> connector as an inline SVG; horizontal from sm up, vertical below. */
export function WorkflowDiagram({ flow }: { flow: UseCaseFlow }) {
  const nodes = nodesOf(flow);
  const label = describeFlow(flow);
  const hWidth = nodes.length * W + (nodes.length - 1) * GAP_X;
  const vHeight = nodes.length * H + (nodes.length - 1) * GAP_Y;

  return (
    <figure className="rounded-xl border border-border bg-card p-4 shadow-card sm:p-6">
      <svg
        role="img"
        aria-label={label}
        viewBox={`0 0 ${hWidth} ${H}`}
        className="hidden w-full sm:block"
        style={{ maxWidth: hWidth }}
      >
        {nodes.map((n, i) => {
          const x = i * (W + GAP_X);
          return (
            <g key={i}>
              <Box x={x} y={0} w={W} {...n} />
              {i < nodes.length - 1 && (
                <g className="fill-muted-foreground stroke-muted-foreground">
                  <line x1={x + W + 6} y1={H / 2} x2={x + W + GAP_X - 10} y2={H / 2} strokeWidth={1.5} />
                  <path d={`M${x + W + GAP_X - 4} ${H / 2} l-7 -4.5 v9 z`} strokeWidth={0} />
                </g>
              )}
            </g>
          );
        })}
      </svg>
      <svg
        role="img"
        aria-label={label}
        viewBox={`0 0 ${V_W} ${vHeight}`}
        className="mx-auto block w-full sm:hidden"
        style={{ maxWidth: V_W + 40 }}
      >
        {nodes.map((n, i) => {
          const y = i * (H + GAP_Y);
          return (
            <g key={i}>
              <Box x={0} y={y} w={V_W} {...n} />
              {i < nodes.length - 1 && (
                <g className="fill-muted-foreground stroke-muted-foreground">
                  <line x1={V_W / 2} y1={y + H + 4} x2={V_W / 2} y2={y + H + GAP_Y - 9} strokeWidth={1.5} />
                  <path d={`M${V_W / 2} ${y + H + GAP_Y - 3} l-4.5 -7 h9 z`} strokeWidth={0} />
                </g>
              )}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
