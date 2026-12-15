"use client";

import { ArrowUpRight } from "lucide-react";
import { useEffect, useRef, useState, type ComponentType, type ReactNode } from "react";
import type { StepKindInfo, StepTone } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import {
  NODE_H,
  NODE_W,
  formatDuration,
  humanizeId,
  isDimmed,
  type BuilderStep,
  type NodeRunState,
  type NodeRunStatus,
} from "./graph";
import { RUN_STATUS_LABEL, kindIcon, stepSummary, toneOf } from "./kinds";

export { NODE_H, NODE_W };

/** The small tinted square that carries a node's icon: the only colour on a node. */
export function IconTile({
  icon: Icon,
  tone,
  size = 24,
  className,
}: {
  icon: ComponentType<{ className?: string }>;
  tone: StepTone;
  size?: number;
  className?: string;
}) {
  return (
    <span
      data-tone={tone}
      className={cn("wf-tile", className)}
      style={{ width: size, height: size }}
    >
      <Icon className={size >= 24 ? "h-3.5 w-3.5" : "h-3 w-3"} />
    </span>
  );
}

const RING_COLOR: Record<NodeRunStatus, string> = {
  queued: "rgb(var(--wf-ring))",
  running: "rgb(var(--wf-text))",
  succeeded: "rgb(var(--wf-ok))",
  failed: "rgb(var(--wf-err))",
  cancelled: "rgb(var(--wf-ring))",
  skipped: "rgb(var(--wf-ring))",
  simulated: "rgb(var(--wf-warn))",
};

/**
 * A node's status: a hollow ring at rest, an arc that turns while the step
 * runs, a check once it is done, and so on. The status is also there as text
 * for assistive technology.
 */
export function StatusRing({ status, size = 16 }: { status?: NodeRunStatus; size?: number }) {
  const { t } = useI18n();
  const color = status ? RING_COLOR[status] : "rgb(var(--wf-ring))";
  const label = status ? t(RUN_STATUS_LABEL[status]) : undefined;
  return (
    <span
      data-status={status ?? "idle"}
      title={label}
      className="relative grid shrink-0 place-items-center"
      style={{ width: size, height: size }}
    >
      <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden>
        {status === "running" ? (
          <>
            <circle
              cx="8"
              cy="8"
              r="6.25"
              stroke="rgb(var(--wf-ring))"
              strokeWidth="1.5"
              opacity="0.5"
            />
            <path
              className="wf-spin"
              d="M8 1.75a6.25 6.25 0 0 1 6.25 6.25"
              stroke={color}
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </>
        ) : (
          <circle
            cx="8"
            cy="8"
            r="6.25"
            stroke={color}
            strokeWidth="1.5"
            strokeDasharray={status === "skipped" || status === "cancelled" ? "2.4 2.4" : undefined}
          />
        )}
        {status === "succeeded" && (
          <path
            d="M5.2 8.2l1.9 1.9 3.7-4"
            stroke={color}
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}
        {status === "failed" && (
          <path
            d="M5.9 5.9l4.2 4.2M10.1 5.9l-4.2 4.2"
            stroke={color}
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        )}
        {status === "simulated" && <circle cx="8" cy="8" r="2" fill={color} />}
      </svg>
      {label && <span className="sr-only">{label}</span>}
    </span>
  );
}

/** A count of problems, pinned to a node's corner. */
export function ProblemMark({ errors, warnings }: { errors: number; warnings: number }) {
  const { t } = useI18n();
  if (errors + warnings === 0) return null;
  const isError = errors > 0;
  const count = isError ? errors : warnings;
  const label = t(isError ? "{count} problems" : "{count} warnings", { count });
  return (
    <span
      aria-label={label}
      title={label}
      className="absolute -right-1.5 -top-1.5 z-10 grid h-4 min-w-4 place-items-center rounded-full px-1 font-mono text-[10px] font-semibold leading-none"
      style={{
        backgroundColor: `rgb(var(${isError ? "--wf-err" : "--wf-warn"}))`,
        color: "rgb(var(--wf-node))",
      }}
    >
      {count}
    </span>
  );
}

/**
 * The header every node shares: icon tile, the step's name over its kind, and
 * the status ring. Double-click the name to rename (when `onRename` is given).
 */
export function NodeHeader({
  icon,
  tone,
  name,
  kind,
  status,
  kindMark,
  onRename,
  renameLabel = "Step name",
}: {
  icon: ComponentType<{ className?: string }>;
  tone: StepTone;
  name: string;
  kind: string;
  status?: NodeRunStatus;
  /** A marker after the kind (e.g. "writes outside the platform"). */
  kindMark?: ReactNode;
  onRename?: (next: string) => void;
  renameLabel?: string;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState(name);
  const [editing, setEditing] = useState(false);
  useEffect(() => setDraft(name), [name]);

  // Enter commits and unmounts the input, which may blur it: commit once.
  const open = useRef(false);
  function commit(value: string) {
    if (!open.current) return;
    open.current = false;
    setEditing(false);
    const next = value.trim();
    if (next && next !== name) onRename?.(next);
    setDraft(name);
  }

  return (
    <div className="flex shrink-0 items-center gap-2 px-2.5" style={{ height: NODE_H - 2 }}>
      <IconTile icon={icon} tone={tone} />
      <div className="min-w-0 flex-1">
        {editing ? (
          <input
            autoFocus
            value={draft}
            aria-label={t(renameLabel)}
            onChange={(e) => setDraft(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
            onBlur={() => commit(draft)}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === "Enter") commit(draft);
              if (e.key === "Escape") commit(name);
            }}
            className="nodrag block h-[18px] w-full rounded-sm border border-accent bg-transparent px-1 text-[13px] font-semibold leading-[18px] focus:outline-none"
            style={{ color: "rgb(var(--wf-text))" }}
          />
        ) : (
          <p
            title={onRename ? t("Double-click to rename") : name}
            onDoubleClick={
              onRename
                ? () => {
                    open.current = true;
                    setEditing(true);
                  }
                : undefined
            }
            className="truncate text-[13px] font-semibold leading-[18px]"
          >
            {name}
          </p>
        )}
        <p className="wf-muted flex items-center gap-1 text-[11px] leading-[14px]">
          <span className="truncate">{kind}</span>
          {kindMark}
        </p>
      </div>
      <StatusRing status={status} />
    </div>
  );
}

/**
 * A step node: compact, monochrome, colour only in the icon tile and the
 * status ring. `children` is the body of the taller kinds (a condition's
 * branch rows). Recedes while a run that did not reach it is shown.
 */
export function StepCard({
  step,
  info,
  title,
  selected,
  errorCount = 0,
  warningCount = 0,
  run,
  onRename,
  height,
  recede = true,
  children,
}: {
  step: BuilderStep;
  info: StepKindInfo | undefined;
  /** The name shown; defaults to the id made readable. */
  title?: string;
  selected?: boolean;
  errorCount?: number;
  warningCount?: number;
  run?: NodeRunState;
  /** Receives what was typed; the editor derives the id from it. */
  onRename?: (next: string) => void;
  height?: number;
  /** Fade the card itself when the run did not reach it; false when a parent fades it with its handles. */
  recede?: boolean;
  children?: ReactNode;
}) {
  const { t } = useI18n();
  const hover = [
    ...stepSummary(step.params, info),
    ...(run?.durationMs != null ? [formatDuration(run.durationMs)] : []),
    ...(run?.reason ? [t(run.reason)] : []),
  ].join("\n");

  return (
    <div
      data-testid={`step-${step.id}`}
      data-selected={selected || undefined}
      data-dimmed={isDimmed(run) || undefined}
      title={hover || undefined}
      style={{ width: NODE_W, height: height ?? NODE_H }}
      className={cn(
        "wf-node relative flex flex-col text-left",
        recede && isDimmed(run) && "wf-dimmed",
      )}
    >
      <NodeHeader
        icon={kindIcon(step.kind)}
        tone={toneOf(info)}
        name={title ?? humanizeId(step.id)}
        kind={t(info?.label ?? step.kind)}
        status={run?.status}
        onRename={onRename}
        kindMark={
          info?.writes_external ? (
            <span
              role="img"
              title={t("Writes outside the platform")}
              aria-label={t("Writes outside the platform")}
              className="shrink-0"
            >
              <ArrowUpRight className="h-3 w-3" />
            </span>
          ) : undefined
        }
      />
      {children}
      <ProblemMark errors={errorCount} warnings={warningCount} />
    </div>
  );
}
