"use client";

import { useEffect, useState } from "react";
import { ArrowLeft, Ban, Download, RotateCcw } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";
import { Alert, Button, Segmented } from "../../ui";
import { Pager } from "../../patterns/Pager";
import { ResultLine } from "../../patterns/ResultLine";
import { StatRow, StatTile } from "../../patterns/StatTile";
import { Table, type Column } from "../../patterns/Table";
import {
  cancelBatchJob,
  downloadBatchResults,
  getBatchJob,
  retryFailedBatchItems,
  type BatchItem,
  type BatchItemStatus,
  type BatchResultFormat,
} from "@/lib/api/documents_batch";
import {
  OPERATION_LABELS,
  ProgressBar,
  StatusBadge,
  formatDuration,
  formatWhen,
  isActive,
} from "./shared";

const PAGE = 50;
type Filter = "all" | BatchItemStatus;

function summaryText(summary: Record<string, unknown> | null): string {
  if (!summary) return "";
  return Object.entries(summary)
    .map(([k, v]) => `${k}: ${String(v)}`)
    .join(" · ");
}

export function JobDetail({
  jobId,
  active,
  onBack,
  onChanged,
}: {
  jobId: string;
  active: boolean;
  onBack: () => void;
  onChanged: () => void;
}) {
  const { t } = useI18n();
  const [filter, setFilter] = useState<Filter>("all");
  const [page, setPage] = useState(1);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [polling, setPolling] = useState(true);

  const state = usePolling(
    async () => {
      const job = await getBatchJob(jobId, {
        status: filter === "all" ? undefined : filter,
        offset: (page - 1) * PAGE,
        limit: PAGE,
      });
      setPolling(isActive(job));
      return job;
    },
    2500,
    active && polling,
  );
  const job = state.data;
  const { refresh } = state;

  useEffect(() => {
    refresh();
  }, [filter, page, refresh]);

  async function act(kind: string, fn: () => Promise<unknown>) {
    setBusy(kind);
    setError(null);
    try {
      await fn();
      setPolling(true);
      state.refresh();
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const columns: Column<BatchItem>[] = [
    { key: "position", header: "#", render: (i) => i.position + 1, className: "w-12 tabular-nums" },
    {
      key: "file",
      header: "File",
      render: (i) => <span className="font-medium">{i.filename}</span>,
      sortAccessor: (i) => i.filename,
    },
    { key: "status", header: "Status", render: (i) => <StatusBadge status={i.status} /> },
    {
      key: "detail",
      header: "Result",
      render: (i) =>
        i.error ? (
          <span className="line-clamp-1 text-rose-600 dark:text-rose-400">{i.error}</span>
        ) : (
          <span className="text-muted-foreground">{summaryText(i.summary) || i.output_name || ""}</span>
        ),
    },
    { key: "attempts", header: "Attempts", render: (i) => i.attempts, className: "tabular-nums" },
    {
      key: "latency",
      header: "Time",
      render: (i) => (i.latency_ms == null ? "—" : `${(i.latency_ms / 1000).toFixed(1)} s`),
      sortAccessor: (i) => i.latency_ms,
      className: "tabular-nums",
    },
  ];

  const pageCount = job ? Math.max(1, Math.ceil(job.items_total / PAGE)) : 1;
  const download = (format: BatchResultFormat) =>
    job && act(`download-${format}`, () => downloadBatchResults(job, format));

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <Button variant="ghost" size="sm" onClick={onBack} aria-label={t("Back to jobs")}>
            <ArrowLeft className="h-4 w-4" />
          </Button>
          <div className="min-w-0">
            <h2 className="truncate text-lg font-semibold text-foreground">{job?.name ?? jobId}</h2>
            <p className="text-xs text-muted-foreground">
              {job ? `${t(OPERATION_LABELS[job.operation] ?? job.operation)} · ${jobId}` : jobId}
            </p>
          </div>
          {job && <StatusBadge status={job.status} />}
        </div>
        {job && (
          <div className="flex flex-wrap gap-2">
            {isActive(job) && (
              <Button
                variant="secondary"
                size="sm"
                loading={busy === "cancel"}
                onClick={() => act("cancel", () => cancelBatchJob(jobId))}
              >
                <Ban className="h-4 w-4" /> {t("Cancel")}
              </Button>
            )}
            {!isActive(job) && job.counts.failed + job.counts.cancelled > 0 && (
              <Button
                variant="secondary"
                size="sm"
                loading={busy === "retry"}
                onClick={() => act("retry", () => retryFailedBatchItems(jobId))}
              >
                <RotateCcw className="h-4 w-4" /> {t("Retry failed")}
              </Button>
            )}
            {(["jsonl", "csv", "zip"] as const).map((format) => (
              <Button
                key={format}
                variant="secondary"
                size="sm"
                loading={busy === `download-${format}`}
                disabled={job.counts.done + job.counts.failed === 0}
                onClick={() => download(format)}
              >
                <Download className="h-4 w-4" /> {format.toUpperCase()}
              </Button>
            ))}
          </div>
        )}
      </div>

      {error && <Alert className="mb-4">{error}</Alert>}
      {job?.error && <Alert className="mb-4">{job.error}</Alert>}

      {job && (
        <>
          <StatRow className="mb-4 lg:grid-cols-4">
            <StatTile label="Progress" value={`${Math.round(job.progress * 100)}%`} meter={<ProgressBar job={job} />} />
            <StatTile label="Done" value={job.counts.done} />
            <StatTile label="Failed" value={job.counts.failed} />
            <StatTile
              label="Duration"
              value={formatDuration(job)}
              detail={t("Started {when}", { when: formatWhen(job.started_at ?? job.created_at) })}
            />
          </StatRow>
        </>
      )}

      <div className="mb-3">
        <Segmented<Filter>
          value={filter}
          onChange={(next) => {
            setFilter(next);
            setPage(1);
          }}
          options={[
            { value: "all", label: t("All") },
            { value: "running", label: t("Running") },
            { value: "done", label: t("Done") },
            { value: "failed", label: t("Failed") },
            { value: "pending", label: t("Pending") },
          ]}
        />
      </div>
      {job && (
        <ResultLine
          shown={job.items.length}
          total={job.items_total}
          noun="files"
          pager={
            <Pager
              page={page}
              pageCount={pageCount}
              onPrev={() => setPage(Math.max(1, page - 1))}
              onNext={() => setPage(Math.min(pageCount, page + 1))}
            />
          }
        />
      )}
      <Table
        columns={columns}
        rows={job?.items ?? null}
        getRowKey={(i) => String(i.position)}
        loading={state.loading}
        error={state.error}
        emptyLabel="No files match this filter"
        expandedKey={expanded}
        onRowClick={(i) => setExpanded(expanded === String(i.position) ? null : String(i.position))}
        renderExpanded={(i) => (
          <dl className="grid gap-1 text-xs sm:grid-cols-[120px_1fr]">
            <dt className="text-muted-foreground">{t("Error")}</dt>
            <dd className="break-words">{i.error ?? "—"}</dd>
            <dt className="text-muted-foreground">{t("Output")}</dt>
            <dd>{i.output_name ?? "—"}</dd>
            <dt className="text-muted-foreground">{t("Updated")}</dt>
            <dd>{formatWhen(i.updated_at)}</dd>
          </dl>
        )}
      />
    </div>
  );
}
