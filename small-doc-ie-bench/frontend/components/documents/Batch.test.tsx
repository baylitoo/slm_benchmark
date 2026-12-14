import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { BatchJob, BatchOperation } from "@/lib/api/documents_batch";

const JOB: BatchJob = {
  id: "dbj_1",
  name: "March supplier invoices",
  operation: "extract",
  params: { schema_name: "invoice", model_profile: "nuextract3" },
  source: "upload",
  status: "completed",
  mode: "inline",
  error: null,
  counts: { total: 3, pending: 0, running: 0, done: 2, failed: 1, cancelled: 0 },
  progress: 1,
  created_at: "2026-12-14T10:00:00Z",
  started_at: "2026-12-14T10:00:00Z",
  finished_at: "2026-12-14T10:00:12Z",
};

const OPERATIONS: BatchOperation[] = [
  { id: "classify", label: "Classify", available: true, required: [], pdf_only: false },
  { id: "pii", label: "Detect PII", available: false, required: [], pdf_only: false },
];

const { startBatchJob } = vi.hoisted(() => ({
  startBatchJob: vi.fn(async (_input: unknown) => ({ job: { id: "dbj_2" }, mode: "inline" })),
}));

vi.mock("@/lib/api/documents_batch", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_batch")>();
  return {
    ...actual,
    listBatchJobs: vi.fn(async () => ({ jobs: [JOB], total: 1 })),
    listBatchOperations: vi.fn(async () => OPERATIONS),
    getBatchJob: vi.fn(async () => ({ ...JOB, items: [], items_total: 0, items_offset: 0 })),
    startBatchJob,
  };
});

import { listBatchJobs } from "@/lib/api/documents_batch";
import { Batch } from "./Batch";

describe("Batch", () => {
  it("lists jobs with progress and starts a new job through the wizard", async () => {
    render(<Batch active />);
    expect(await screen.findByText("March supplier invoices")).toBeInTheDocument();
    expect(screen.getByText("3/3")).toBeInTheDocument();

    const newBatch = screen.getByRole("button", { name: /New batch/ });
    await waitFor(() => expect(newBatch).not.toBeDisabled());
    fireEvent.click(newBatch);
    const file = new File(["Invoice INV-7"], "inv-7.txt", { type: "text/plain" });
    fireEvent.change(screen.getByLabelText("Documents"), { target: { files: [file] } });
    expect(screen.getByText("inv-7.txt")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));

    expect(screen.getByRole("button", { name: /Detect PII/ })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /Classify/ }));
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    fireEvent.click(screen.getByRole("button", { name: "Start batch" }));

    await waitFor(() => expect(startBatchJob).toHaveBeenCalledTimes(1));
    expect(startBatchJob).toHaveBeenCalledWith(
      expect.objectContaining({ operation: "classify", params: { backend: "rules" }, files: [file] }),
    );
  });

  it("pages through older jobs", async () => {
    vi.mocked(listBatchJobs).mockImplementation(async () => ({ jobs: [JOB], total: 120 }));
    render(<Batch active />);
    expect(await screen.findByText("March supplier invoices")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    await waitFor(() => expect(listBatchJobs).toHaveBeenLastCalledWith(50, 50));
  });
});
