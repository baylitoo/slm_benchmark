"use client";

import { useEffect, useRef, useState } from "react";
import { Plus } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { usePolling } from "@/lib/usePolling";
import { Button } from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { Pager } from "../patterns/Pager";
import { ResultLine } from "../patterns/ResultLine";
import { listBatchJobs, listBatchOperations } from "@/lib/api/documents_batch";
import { JobDetail } from "./batch/JobDetail";
import { JobsTable } from "./batch/JobsTable";
import { NewJobDialog } from "./batch/NewJobDialog";
import { isActive } from "./batch/shared";

const PAGE = 50;

export function Batch({ active }: { active: boolean }) {
  const { t } = useI18n();
  const operations = useAsync("documents-batch-operations", listBatchOperations);
  const [creating, setCreating] = useState(false);
  const [openJob, setOpenJob] = useState<string | null>(null);
  const [anyRunning, setAnyRunning] = useState(true);
  const [page, setPage] = useState(1);

  const jobs = usePolling(
    async () => {
      const result = await listBatchJobs(PAGE, (page - 1) * PAGE);
      setAnyRunning(result.jobs.some(isActive));
      return result;
    },
    3000,
    active && !openJob && anyRunning,
  );
  const pageCount = Math.max(1, Math.ceil((jobs.data?.total ?? 0) / PAGE));

  const { refresh } = jobs;
  const firstPage = useRef(true);
  useEffect(() => {
    if (firstPage.current) {
      firstPage.current = false;
      return;
    }
    refresh();
  }, [page, refresh]);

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
      {jobs.data && (
        <ResultLine
          shown={jobs.data.jobs.length}
          total={jobs.data.total}
          noun="jobs"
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
          setPage(1);
          jobs.refresh();
          setOpenJob(job.id);
        }}
      />
    </div>
  );
}
