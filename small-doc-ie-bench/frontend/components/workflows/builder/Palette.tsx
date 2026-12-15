"use client";

import { ExternalLink, FileText, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { StepKindInfo, WorkflowStepKind } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { TextInput } from "../../ui";
import {
  GROUP_LABELS,
  GROUP_ORDER,
  StartIcon,
  TRIGGER_TONE,
  groupOf,
  kindIcon,
  toneOf,
} from "./kinds";
import { IconTile } from "./StepCard";

export const STEP_DRAG_TYPE = "application/x-adbi-workflow-step";

function useFiltered(catalog: StepKindInfo[], query: string) {
  const { t } = useI18n();
  return useMemo(() => {
    const q = query.trim().toLowerCase();
    const match = (info: StepKindInfo) =>
      !q ||
      [info.kind, info.label, t(info.label), info.description, t(info.description)].some((s) =>
        s.toLowerCase().includes(q),
      );
    return GROUP_ORDER.map((group) => ({
      group,
      items: catalog.filter((info) => groupOf(info) === group && match(info)),
    })).filter((g) => g.items.length > 0);
  }, [catalog, query, t]);
}

function StepEntry({
  info,
  onPick,
  draggable,
  compact,
}: {
  info: StepKindInfo;
  onPick: (kind: WorkflowStepKind) => void;
  draggable?: boolean;
  compact?: boolean;
}) {
  const { t } = useI18n();
  const Icon = kindIcon(info.kind);
  return (
    <div
      role="button"
      tabIndex={0}
      draggable={draggable}
      onDragStart={(e) => {
        e.dataTransfer.setData(STEP_DRAG_TYPE, info.kind);
        e.dataTransfer.effectAllowed = "copy";
      }}
      onClick={() => onPick(info.kind)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onPick(info.kind);
        }
      }}
      title={t(info.description)}
      aria-label={t("Add step: {label}", { label: t(info.label) })}
      className={cn(
        "flex w-full select-none items-center gap-2 rounded border border-transparent px-2 text-left transition hover:border-border hover:bg-muted focus-visible:border-accent focus-visible:outline-none",
        compact ? "py-1" : "py-1.5",
        draggable ? "cursor-grab active:cursor-grabbing" : "cursor-pointer",
      )}
    >
      <IconTile icon={Icon} tone={toneOf(info)} size={compact ? 20 : 24} />
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-1 text-xs font-medium text-foreground">
          <span className="truncate">{t(info.label)}</span>
          {info.writes_external && (
            <ExternalLink className="h-3 w-3 shrink-0 text-amber-600 dark:text-amber-400" />
          )}
        </span>
        {!compact && (
          <span className="line-clamp-2 text-[11px] leading-4 text-muted-foreground">
            {t(info.description)}
          </span>
        )}
      </span>
    </div>
  );
}

function GroupTitle({ children }: { children: string }) {
  const { t } = useI18n();
  return (
    <p className="px-2 pb-1 pt-3 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
      {t(children)}
    </p>
  );
}

/** Left rail: every step kind, searchable and grouped. Drag one onto the canvas or click to append. */
export function Palette({
  catalog,
  onAdd,
  onSelectStart,
  onAddNote,
}: {
  catalog: StepKindInfo[];
  onAdd: (kind: WorkflowStepKind) => void;
  onSelectStart: () => void;
  onAddNote: () => void;
}) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const groups = useFiltered(catalog, query);
  const q = query.trim().toLowerCase();
  const showStatic = (label: string) => !q || t(label).toLowerCase().includes(q);

  return (
    <aside
      aria-label={t("Steps")}
      className="flex w-60 shrink-0 flex-col border-r border-border bg-card"
    >
      <div className="relative border-b border-border p-2">
        <Search className="pointer-events-none absolute left-4 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
        <TextInput
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search steps"
          aria-label="Search steps"
          className="h-8 pl-7 text-xs"
        />
      </div>
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-1 pb-3">
        {showStatic("Workflow input") && (
          <>
            <GroupTitle>Trigger</GroupTitle>
            <button
              type="button"
              onClick={onSelectStart}
              className="flex w-full items-center gap-2 rounded border border-transparent px-2 py-1.5 text-left transition hover:border-border hover:bg-muted"
            >
              <IconTile icon={StartIcon} tone={TRIGGER_TONE} />
              <span className="min-w-0 flex-1">
                <span className="block text-xs font-medium text-foreground">
                  {t("Workflow input")}
                </span>
                <span className="block text-[11px] leading-4 text-muted-foreground">
                  {t("Declare the fields a run receives.")}
                </span>
              </span>
            </button>
          </>
        )}
        {groups.map(({ group, items }) => (
          <div key={group}>
            <GroupTitle>{GROUP_LABELS[group]}</GroupTitle>
            {items.map((info) => (
              <StepEntry key={info.kind} info={info} onPick={onAdd} draggable />
            ))}
          </div>
        ))}
        {showStatic("Sticky note") && (
          <>
            <GroupTitle>Canvas</GroupTitle>
            <p className="px-2 pb-1 text-[11px] leading-4 text-muted-foreground">
              {t(
                "Branch: add a Condition and link each of its branches. Parallel: add two steps after the same step. Merge: link several steps into one.",
              )}
            </p>
            <button
              type="button"
              onClick={onAddNote}
              className="flex w-full items-center gap-2 rounded border border-transparent px-2 py-1.5 text-left text-xs font-medium text-foreground transition hover:border-border hover:bg-muted"
            >
              <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
              {t("Sticky note")}
            </button>
          </>
        )}
        {groups.length === 0 && q && (
          <p className="px-2 py-4 text-xs text-muted-foreground">{t("No step matches.")}</p>
        )}
      </div>
    </aside>
  );
}

/** The menu opened by "+" on a node or by dropping a link on empty canvas. */
export function QuickAdd({
  catalog,
  at,
  onPick,
  onClose,
}: {
  catalog: StepKindInfo[];
  /** Viewport coordinates of the menu's top-left corner. */
  at: { x: number; y: number };
  onPick: (kind: WorkflowStepKind) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const groups = useFiltered(catalog, query);
  const ref = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    function onDown(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  const maxX = typeof window === "undefined" ? at.x : Math.max(8, window.innerWidth - 272);
  const maxY = typeof window === "undefined" ? at.y : Math.max(8, window.innerHeight - 340);
  const first = groups[0]?.items[0];

  return (
    <div
      ref={ref}
      role="dialog"
      aria-label={t("Add a step")}
      style={{ left: Math.min(at.x, maxX), top: Math.min(at.y, maxY) }}
      className="fixed z-50 flex max-h-80 w-64 flex-col rounded border border-border bg-card shadow-elevated"
    >
      <div className="border-b border-border p-2">
        <TextInput
          ref={inputRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && first) onPick(first.kind);
          }}
          placeholder="Search steps"
          aria-label="Search steps"
          className="h-8 text-xs"
        />
      </div>
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-1 pb-2">
        {groups.map(({ group, items }) => (
          <div key={group}>
            <GroupTitle>{GROUP_LABELS[group]}</GroupTitle>
            {items.map((info) => (
              <StepEntry key={info.kind} info={info} onPick={onPick} compact />
            ))}
          </div>
        ))}
        {groups.length === 0 && (
          <p className="px-2 py-4 text-xs text-muted-foreground">{t("No step matches.")}</p>
        )}
      </div>
    </div>
  );
}
