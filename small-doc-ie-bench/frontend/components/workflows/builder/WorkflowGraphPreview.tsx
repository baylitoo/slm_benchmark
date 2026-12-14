"use client";

import { useMemo } from "react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { StatusDot } from "../../ui";
import { edgePath, edgesOf, fromSpec, layoutGraph, START, type NodeRunStatus } from "./graph";
import { RUN_STATUS_LABEL, RUN_STATUS_TONE, kindIcon } from "./kinds";

export interface PreviewStep {
  id: string;
  kind: string;
  needs?: string[] | null;
  when?: string | null;
}

const W = 168;
const H = 36;

/**
 * A compact, read-only, top-down drawing of a workflow: one small card per
 * step, laid out by the Builder's layout. Takes a spec's steps as they are
 * saved (a step without `needs` follows the one before it); `statuses` tints
 * the steps of a run.
 */
export function WorkflowGraphPreview({
  steps,
  statuses,
  className,
}: {
  steps: PreviewStep[];
  statuses?: Record<string, NodeRunStatus>;
  className?: string;
}) {
  const { t } = useI18n();
  const { nodes, layout, edges } = useMemo(() => {
    const doc = fromSpec({ steps: steps as never });
    const laid = layoutGraph(doc.steps, {
      orientation: "TB",
      noStart: true,
      nodeW: W,
      nodeH: H,
      gapMain: 28,
      gapCross: 16,
      lane: 12,
    });
    return {
      nodes: doc.steps,
      layout: laid,
      edges: edgesOf(doc.steps).filter((e) => e.source !== START),
    };
  }, [steps]);

  if (nodes.length === 0) return null;
  const pad = 4;

  return (
    <div
      role="img"
      aria-label={t("Workflow graph: {steps}", { steps: nodes.map((n) => n.id).join(", ") })}
      className={cn("relative shrink-0", className)}
      style={{ width: layout.width + pad * 2, height: layout.height + pad * 2 }}
    >
      <svg
        className="pointer-events-none absolute inset-0 text-border"
        width={layout.width + pad * 2}
        height={layout.height + pad * 2}
        aria-hidden
      >
        {edges.map((edge) => {
          const a = layout.nodes[edge.source];
          const b = layout.nodes[edge.target];
          if (!a || !b) return null;
          const d = edgePath(
            { x: a.x + W / 2 + pad, y: a.y + H + pad },
            { x: b.x + W / 2 + pad, y: b.y + pad },
            layout.routes[edge.id] && {
              waypoints: layout.routes[edge.id].waypoints.map((w) => ({
                in: { x: w.in.x + pad, y: w.in.y + pad },
                out: { x: w.out.x + pad, y: w.out.y + pad },
              })),
            },
            false,
          );
          const conditional = !!nodes.find((n) => n.id === edge.target)?.when;
          return (
            <path
              key={edge.id}
              d={d}
              fill="none"
              stroke="currentColor"
              strokeWidth={1.5}
              strokeDasharray={conditional ? "4 3" : undefined}
            />
          );
        })}
      </svg>
      {nodes.map((node) => {
        const at = layout.nodes[node.id];
        const Icon = kindIcon(node.kind);
        const status = statuses?.[node.id];
        return (
          <div
            key={node.id}
            title={status ? `${node.id} · ${t(RUN_STATUS_LABEL[status])}` : node.id}
            className="absolute flex items-center gap-1.5 rounded border border-border bg-card px-2"
            style={{ left: at.x + pad, top: at.y + pad, width: W, height: H }}
          >
            <Icon className="h-3.5 w-3.5 shrink-0 text-accent" />
            <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-foreground">
              {node.id}
            </span>
            {status && <StatusDot tone={RUN_STATUS_TONE[status]} pulse={status === "running"} />}
          </div>
        );
      })}
    </div>
  );
}
