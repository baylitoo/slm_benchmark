"use client";

import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { ApiError, ApiUnavailable } from "@/lib/api/core";
import { getWorkflowDefinition } from "@/lib/api/workflows";
import { Dialog, Skeleton } from "../ui";
import { WorkflowGraphPreview, type PreviewStep } from "./builder/WorkflowGraphPreview";

export type WorkflowStepsState =
  | { status: "loading" }
  | { status: "ready"; steps: PreviewStep[]; updatedAt: string | null }
  | { status: "missing" }
  | { status: "error"; message: string };

/** The saved steps of a workflow, fetched once `name` is set (null = do not fetch). */
export function useWorkflowSteps(name: string | null): WorkflowStepsState | null {
  const [state, setState] = useState<WorkflowStepsState | null>(null);
  useEffect(() => {
    if (!name) {
      setState(null);
      return;
    }
    let cancelled = false;
    setState({ status: "loading" });
    getWorkflowDefinition(name)
      .then((definition) => {
        if (!cancelled) {
          setState({ status: "ready", steps: definition.steps, updatedAt: definition.updated_at });
        }
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        const missing =
          e instanceof ApiUnavailable || (e instanceof ApiError && e.status === 404);
        setState(
          missing
            ? { status: "missing" }
            : { status: "error", message: e instanceof Error ? e.message : String(e) },
        );
      });
    return () => {
      cancelled = true;
    };
  }, [name]);
  return state;
}

/** The graph of a saved workflow; fetches when mounted. */
export function WorkflowStepsPreview({ name }: { name: string }) {
  const { t } = useI18n();
  const state = useWorkflowSteps(name);
  if (!state || state.status === "loading") return <Skeleton className="h-24 w-44" />;
  if (state.status === "missing") {
    return (
      <p className="text-xs text-muted-foreground">
        {t("This workflow is not saved on this server, so its steps cannot be drawn.")}
      </p>
    );
  }
  if (state.status === "error") {
    return (
      <p className="text-xs text-muted-foreground">
        {t("Could not load the workflow.")} {state.message}
      </p>
    );
  }
  return (
    <div className="scroll-thin max-h-80 overflow-auto">
      <WorkflowGraphPreview steps={state.steps} />
    </div>
  );
}

/** A table cell: the workflow name, opening its graph on demand. */
export function WorkflowPreviewButton({ name }: { name: string }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          setOpen(true);
        }}
        aria-label={t("Preview workflow {name}", { name })}
        title={t("Preview workflow {name}", { name })}
        className="rounded font-mono text-xs text-foreground underline decoration-border underline-offset-2 hover:decoration-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
      >
        {name}
      </button>
      {open && (
        <Dialog open onClose={() => setOpen(false)} title={name} className="max-w-md">
          <WorkflowStepsPreview name={name} />
        </Dialog>
      )}
    </>
  );
}

/** Under a workflow name field: a closed "Show steps" line that fetches when opened. */
export function WorkflowPreviewDisclosure({ name }: { name: string }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const target = name.trim();
  useEffect(() => setOpen(false), [target]);
  if (!target) return null;
  const Icon = open ? ChevronDown : ChevronRight;
  return (
    <div className="mt-1.5">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1 rounded text-xs text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
      >
        <Icon className="h-3 w-3" />
        {t(open ? "Hide steps" : "Show steps")}
      </button>
      {open && (
        <div className="mt-2 rounded border border-border bg-muted/30 p-2">
          <WorkflowStepsPreview name={target} />
        </div>
      )}
    </div>
  );
}
