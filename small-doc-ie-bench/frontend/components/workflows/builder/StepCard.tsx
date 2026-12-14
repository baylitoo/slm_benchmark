"use client";

import { AlertTriangle, ExternalLink } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { StepKindInfo } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Badge, Spinner } from "../../ui";
import { formatDuration, sanitizeStepId, type BuilderStep, type NodeRunState } from "./graph";
import { RUN_STATUS_LABEL, RUN_STATUS_TONE, kindIcon, stepSummary } from "./kinds";

export const NODE_W = 240;
export const NODE_H = 88;

/**
 * The body of a step node: icon, editable name, kind, a short summary of its
 * params, and markers for problems, external writes and the displayed run.
 */
export function StepCard({
  step,
  info,
  selected,
  errorCount = 0,
  warningCount = 0,
  run,
  onRename,
}: {
  step: BuilderStep;
  info: StepKindInfo | undefined;
  selected?: boolean;
  errorCount?: number;
  warningCount?: number;
  run?: NodeRunState;
  onRename?: (next: string) => void;
}) {
  const { t } = useI18n();
  const Icon = kindIcon(step.kind);
  const [name, setName] = useState(step.id);
  const [editing, setEditing] = useState(false);
  useEffect(() => setName(step.id), [step.id]);
  const summary = stepSummary(step.params, info);
  const writes = info?.writes_external ?? false;

  // Enter commits and unmounts the input, which may blur it: commit once.
  const open = useRef(false);
  function commit(value: string) {
    if (!open.current) return;
    open.current = false;
    setEditing(false);
    const next = sanitizeStepId(value);
    if (next && next !== step.id) onRename?.(next);
    setName(step.id);
  }

  return (
    <div
      data-testid={`step-${step.id}`}
      data-selected={selected || undefined}
      style={{ width: NODE_W, height: NODE_H }}
      className={cn(
        "flex flex-col overflow-hidden rounded border bg-card text-left shadow-card",
        selected ? "border-accent ring-1 ring-accent" : "border-border",
      )}
    >
      <div
        className={cn(
          "flex h-9 shrink-0 items-center gap-2 border-b border-border px-2",
          writes && "border-l-2 border-l-amber-500",
        )}
      >
        <span className="grid h-5 w-5 shrink-0 place-items-center text-accent">
          <Icon className="h-4 w-4" />
        </span>
        {editing ? (
          <input
            autoFocus
            value={name}
            aria-label={t("Step name")}
            onChange={(e) => setName(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
            onBlur={() => commit(name)}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === "Enter") commit(name);
              if (e.key === "Escape") commit(step.id);
            }}
            className="nodrag min-w-0 flex-1 rounded-sm border border-accent bg-card px-1 font-mono text-xs font-semibold text-foreground focus:outline-none"
          />
        ) : (
          <span
            title={onRename ? t("Double-click to rename") : undefined}
            onDoubleClick={
              onRename
                ? () => {
                    open.current = true;
                    setEditing(true);
                  }
                : undefined
            }
            className="min-w-0 flex-1 truncate font-mono text-xs font-semibold text-foreground"
          >
            {step.id}
          </span>
        )}
        {writes && (
          <span
            role="img"
            title={t("Writes outside the platform")}
            aria-label={t("Writes outside the platform")}
            className="shrink-0 text-amber-600 dark:text-amber-400"
          >
            <ExternalLink className="h-3.5 w-3.5" />
          </span>
        )}
        {errorCount > 0 ? (
          <Badge tone="err" className="shrink-0 px-1.5">
            <AlertTriangle className="h-3 w-3" />
            <span aria-label={t("{count} problems", { count: errorCount })}>{errorCount}</span>
          </Badge>
        ) : warningCount > 0 ? (
          <Badge tone="warn" className="shrink-0 px-1.5">
            <AlertTriangle className="h-3 w-3" />
            <span aria-label={t("{count} warnings", { count: warningCount })}>{warningCount}</span>
          </Badge>
        ) : null}
      </div>
      <div className="flex min-h-0 flex-1 flex-col justify-center gap-0.5 px-2">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate text-[11px] uppercase tracking-wide text-muted-foreground">
            {t(info?.label ?? step.kind)}
          </span>
          {run && (
            <Badge tone={RUN_STATUS_TONE[run.status]} className="shrink-0 px-1.5 py-0">
              {run.status === "running" && <Spinner className="h-3 w-3" />}
              <span>{t(RUN_STATUS_LABEL[run.status])}</span>
              {run.durationMs !== null && (
                <span className="font-mono tabular-nums">{formatDuration(run.durationMs)}</span>
              )}
            </Badge>
          )}
        </div>
        {summary.length > 0 ? (
          summary.slice(0, run ? 1 : 2).map((line) => (
            <p key={line} className="truncate font-mono text-[11px] text-muted-foreground">
              {line}
            </p>
          ))
        ) : (
          <p className="truncate text-[11px] text-muted-foreground">{t("Not configured yet")}</p>
        )}
      </div>
    </div>
  );
}
