"use client";

import { useMemo } from "react";
import type { StepKindInfo } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import {
  edgesOf,
  fromSpec,
  isDimmed,
  layoutGraph,
  START,
  stepPath,
  type NodeRunStatus,
} from "./graph";
import { RUN_STATUS_LABEL, kindIcon, toneOf } from "./kinds";
import { IconTile, StatusRing } from "./StepCard";

export interface PreviewStep {
  id: string;
  kind: string;
  needs?: string[] | null;
  when?: string | null;
}

const W = 168;
const H = 36;

/**
 * A compact, read-only, top-down drawing of a workflow: one small node per
 * step, laid out by the Builder's layout and drawn like the canvas. Takes a
 * spec's steps as they are saved (a step without `needs` follows the one
 * before it); `statuses` shows a run: its ring on each step, and the steps it
 * did not reach receding.
 */
export function WorkflowGraphPreview({
  steps,
  statuses,
  className,
  catalog,
}: {
  steps: PreviewStep[];
  statuses?: Record<string, NodeRunStatus>;
  className?: string;
  /** The step catalog, when the caller has it: gives each step its catalog hue. */
  catalog?: StepKindInfo[];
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
  const dimmed = (id: string) => {
    const status = statuses?.[id];
    return !!status && isDimmed({ status });
  };

  return (
    <div
      role="img"
      aria-label={t("Workflow graph: {steps}", { steps: nodes.map((n) => n.id).join(", ") })}
      className={cn("workflow-canvas relative shrink-0", className)}
      style={{ width: layout.width + pad * 2, height: layout.height + pad * 2 }}
    >
      <svg
        className="pointer-events-none absolute inset-0"
        width={layout.width + pad * 2}
        height={layout.height + pad * 2}
        aria-hidden
      >
        {edges.map((edge) => {
          const a = layout.nodes[edge.source];
          const b = layout.nodes[edge.target];
          if (!a || !b) return null;
          const route = layout.routes[edge.id];
          const { d } = stepPath(
            { x: a.x + W / 2 + pad, y: a.y + H + pad },
            { x: b.x + W / 2 + pad, y: b.y + pad },
            route && {
              waypoints: route.waypoints.map((w) => ({
                in: { x: w.in.x + pad, y: w.in.y + pad },
                out: { x: w.out.x + pad, y: w.out.y + pad },
              })),
            },
            false,
            { radius: 6 },
          );
          const target = nodes.find((n) => n.id === edge.target);
          return (
            <path
              key={edge.id}
              d={d}
              fill="none"
              stroke="rgb(var(--wf-edge))"
              strokeWidth={1.25}
              strokeDasharray={target?.when ? "4 3" : undefined}
              opacity={dimmed(edge.target) || dimmed(edge.source) ? 0.38 : 1}
            />
          );
        })}
      </svg>
      {nodes.map((node) => {
        const at = layout.nodes[node.id];
        const status = statuses?.[node.id];
        return (
          <div
            key={node.id}
            title={status ? `${node.id} · ${t(RUN_STATUS_LABEL[status])}` : node.id}
            data-dimmed={dimmed(node.id) || undefined}
            className={cn(
              "wf-node absolute flex items-center gap-2 px-2",
              dimmed(node.id) && "wf-dimmed",
            )}
            style={{ left: at.x + pad, top: at.y + pad, width: W, height: H }}
          >
            <IconTile icon={kindIcon(node.kind)} tone={toneOf(
                catalog?.find((c) => c.kind === node.kind),
                node.kind,
              )} size={20} />
            <span className="min-w-0 flex-1 truncate text-xs font-semibold">{node.id}</span>
            {status && <StatusRing status={status} size={14} />}
          </div>
        );
      })}
    </div>
  );
}
