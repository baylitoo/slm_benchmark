"use client";

import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Badge, type BadgeTone } from "../../ui";
import type {
  BatchItemStatus,
  BatchJob,
  BatchJobStatus,
  BatchOperationId,
} from "@/lib/api/documents_batch";

export const OPERATION_LABELS: Record<BatchOperationId, string> = {
  parse: "Parse",
  classify: "Classify",
  tables: "Extract tables",
  extract: "Extract with a schema",
  pii: "Detect PII",
  anonymize: "Anonymize",
  redact: "Redact PDFs",
  summarize: "Summarize",
};

const TONES: Record<BatchJobStatus | BatchItemStatus, BadgeTone> = {
  queued: "neutral",
  pending: "neutral",
  running: "info",
  completed: "ok",
  done: "ok",
  failed: "err",
  cancelled: "warn",
};

export function StatusBadge({ status }: { status: BatchJobStatus | BatchItemStatus }) {
  return <Badge tone={TONES[status]}>{status}</Badge>;
}

export function isActive(job: Pick<BatchJob, "status">): boolean {
  return job.status === "queued" || job.status === "running";
}

/** Done (accent) and failed (rose) segments over a muted track. */
export function ProgressBar({ job, className }: { job: BatchJob; className?: string }) {
  const { t } = useI18n();
  const total = job.counts.total || 1;
  const done = (job.counts.done / total) * 100;
  const failed = (job.counts.failed / total) * 100;
  const settled = job.counts.done + job.counts.failed + job.counts.cancelled;
  return (
    <div className={cn("flex items-center gap-2", className)}>
      <div
        role="progressbar"
        aria-label={t("Progress")}
        aria-valuemin={0}
        aria-valuemax={job.counts.total}
        aria-valuenow={settled}
        className="flex h-1.5 w-full min-w-[80px] overflow-hidden rounded-full bg-muted"
      >
        <div className="h-full bg-accent transition-all" style={{ width: `${done}%` }} />
        <div className="h-full bg-rose-500 transition-all" style={{ width: `${failed}%` }} />
      </div>
      <span className="whitespace-nowrap text-xs tabular-nums text-muted-foreground">
        {settled}/{job.counts.total}
      </span>
    </div>
  );
}

export function formatWhen(iso: string | null): string {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

export function formatDuration(job: Pick<BatchJob, "started_at" | "finished_at">): string {
  if (!job.started_at) return "—";
  const end = job.finished_at ? new Date(job.finished_at).getTime() : Date.now();
  const seconds = Math.max(0, (end - new Date(job.started_at).getTime()) / 1000);
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} min ${Math.round(seconds % 60)} s`;
}
