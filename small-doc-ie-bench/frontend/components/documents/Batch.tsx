"use client";

import { useState } from "react";
import { Plus } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { usePolling } from "@/lib/usePolling";
import { Button } from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { ResultLine } from "../patterns/ResultLine";
import { listBatchJobs, listBatchOperations } from "@/lib/api/documents_batch";
import { JobDetail } from "./batch/JobDetail";
import { JobsTable } from "./batch/JobsTable";
import { NewJobDialog } from "./batch/NewJobDialog";
import { isActive } from "./batch/shared";

export function Batch({ active }: { active: boolean }) {
  const { t } = useI18n();
  const operations = useAsync("documents-batch-operations", listBatchOperations);
  const [creating, setCreating] = useState(false);
  const [openJob, setOpenJob] = useState<string | null>(null);
  const [anyRunning, setAnyRunning] = useState(true);

  const jobs = usePolling(
    async () => {
      const page = await listBatchJobs(100);
      setAnyRunning(page.jobs.some(isActive));
      return page;
    },
    3000,
    active && !openJob && anyRunning,
  );

  if (openJob) {
    return (
      <JobDetail
        jobId={openJob}
        active={active}
        onBack={() => {
          setOpenJob(null);
          setAnyRunning(true);
          jobs.refresh();
        }}
        onChanged={() => setAnyRunning(true)}
      />
    );
  }

  return (
    <div>
      <PageHeader
        title="Batch jobs"
        subtitle="Run hundreds of documents through any document or security operation."
        actions={
          <Button onClick={() => setCreating(true)} disabled={!operations.data}>
            <Plus className="h-4 w-4" /> {t("New batch")}
          </Button>
        }
      />
      {jobs.data && <ResultLine shown={jobs.data.jobs.length} total={jobs.data.total} noun="jobs" />}
      <JobsTable
        jobs={jobs.data?.jobs ?? null}
        loading={jobs.loading}
        error={jobs.error}
        onOpen={(job) => setOpenJob(job.id)}
      />
      <NewJobDialog
        open={creating}
        onClose={() => setCreating(false)}
        operations={operations.data ?? []}
        onStarted={(job) => {
          setAnyRunning(true);
          jobs.refresh();
          setOpenJob(job.id);
        }}
      />
    </div>
  );
}
