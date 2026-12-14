"use client";

import { Layers } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { Table, type Column } from "../../patterns/Table";
import type { BatchJob } from "@/lib/api/documents_batch";
import { OPERATION_LABELS, ProgressBar, StatusBadge, formatDuration, formatWhen } from "./shared";

export function JobsTable({
  jobs,
  loading,
  error,
  onOpen,
}: {
  jobs: BatchJob[] | null;
  loading: boolean;
  error: unknown;
  onOpen: (job: BatchJob) => void;
}) {
  const { t } = useI18n();
  const columns: Column<BatchJob>[] = [
    {
      key: "name",
      header: "Job",
      render: (j) => (
        <div className="min-w-0">
          <div className="truncate font-medium text-foreground">{j.name}</div>
          <div className="truncate text-xs text-muted-foreground">
            {j.source === "upload" ? t("Uploaded files") : j.source}
          </div>
        </div>
      ),
      sortAccessor: (j) => j.name,
    },
    { key: "operation", header: "Operation", render: (j) => t(OPERATION_LABELS[j.operation] ?? j.operation), sortAccessor: (j) => j.operation },
    { key: "status", header: "Status", render: (j) => <StatusBadge status={j.status} /> },
    {
      key: "progress",
      header: "Progress",
      render: (j) => <ProgressBar job={j} className="w-48" />,
      sortAccessor: (j) => j.progress,
    },
    {
      key: "failed",
      header: "Failed",
      render: (j) => (j.counts.failed ? <span className="text-rose-600 dark:text-rose-400">{j.counts.failed}</span> : "0"),
      sortAccessor: (j) => j.counts.failed,
      className: "tabular-nums",
    },
    { key: "duration", header: "Duration", render: (j) => formatDuration(j), className: "tabular-nums" },
    {
      key: "created",
      header: "Created",
      render: (j) => <span className="whitespace-nowrap text-muted-foreground">{formatWhen(j.created_at)}</span>,
      sortAccessor: (j) => j.created_at,
    },
  ];
  return (
    <Table
      columns={columns}
      rows={jobs}
      getRowKey={(j) => j.id}
      loading={loading}
      error={error}
      emptyLabel="No batch jobs yet"
      emptyDescription="Start one to run hundreds of documents through any operation."
      emptyIcon={<Layers className="h-5 w-5" />}
      onRowClick={onOpen}
    />
  );
}
