import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Retention } from "@/components/security/Retention";
import type {
  ErasureRequest,
  PurgeResult,
  RetentionRules,
} from "@/lib/api/security_retention";

const getRetentionRules = vi.fn<(tenant?: string) => Promise<RetentionRules>>();
const previewPurge = vi.fn<() => Promise<PurgeResult>>();
const runPurge = vi.fn<() => Promise<PurgeResult>>();
const listErasureRequests = vi.fn<() => Promise<ErasureRequest[]>>();

vi.mock("@/lib/api/security_retention", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api/security_retention")>()),
  getRetentionRules: (tenant?: string) => getRetentionRules(tenant),
  previewPurge: () => previewPurge(),
  runPurge: () => runPurge(),
  listErasureRequests: () => listErasureRequests(),
}));

const RULE = {
  updated_at: null,
  updated_by: null,
  last_purged_at: null,
  last_purged_count: null,
};

const RULES: RetentionRules = {
  tenant_id: "acme",
  classes: [
    {
      name: "extraction_results",
      description: "Extraction outputs and the extraction audit log.",
      available: true,
      searchable: true,
      erase_action: "delete",
      count: 12,
      oldest_at: "2026-09-01T00:00:00+00:00",
      oldest_age_days: 104,
      rule: { ...RULE, keep_days: 30, legal_hold: false },
    },
    {
      name: "agent_runs",
      description: "Captured agent conversations and their evaluator verdicts.",
      available: true,
      searchable: true,
      erase_action: "delete",
      count: 3,
      oldest_at: null,
      oldest_age_days: null,
      rule: { ...RULE, keep_days: 30, legal_hold: true },
    },
  ],
};

const PREVIEW: PurgeResult = {
  tenant_id: "acme",
  dry_run: true,
  at: "2026-12-14T00:00:00+00:00",
  total_eligible: 7,
  total_purged: 0,
  classes: [
    {
      name: "extraction_results",
      keep_days: 30,
      legal_hold: false,
      cutoff: "2026-11-14T00:00:00+00:00",
      eligible: 7,
      purged: 0,
      skipped: null,
    },
    {
      name: "agent_runs",
      keep_days: 30,
      legal_hold: true,
      cutoff: null,
      eligible: 0,
      purged: 0,
      skipped: "legal_hold",
    },
  ],
};

describe("Retention", () => {
  beforeEach(() => {
    getRetentionRules.mockReset();
    previewPurge.mockReset();
    runPurge.mockReset();
    listErasureRequests.mockReset();
  });

  it("previews before purging and confirms in a dialog", async () => {
    getRetentionRules.mockResolvedValue(RULES);
    previewPurge.mockResolvedValue(PREVIEW);
    runPurge.mockResolvedValue({ ...PREVIEW, dry_run: false, total_purged: 7 });
    render(<Retention active />);

    expect(await screen.findByText("Extraction results")).toBeInTheDocument();
    expect(screen.getByText("104 days")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Preview purge"));
    expect(await screen.findByText("7 older than 30 days")).toBeInTheDocument();
    expect(screen.getAllByText("Legal hold").length).toBeGreaterThan(0);
    expect(runPurge).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText("Purge 7 items"));
    expect(await screen.findByText("Purge complete: 7 items deleted.")).toBeInTheDocument();
    expect(runPurge).toHaveBeenCalledTimes(1);
  });

  it("ignores a late rules response for the previous tenant", async () => {
    let resolveFirst: (r: RetentionRules) => void = () => undefined;
    getRetentionRules.mockImplementation((tenant) =>
      tenant === "globex"
        ? Promise.resolve({ tenant_id: "globex", classes: [RULES.classes[0]] })
        : new Promise((resolve) => {
            resolveFirst = resolve;
          }),
    );
    render(<Retention active />);
    const input = screen.getByLabelText("Tenant");
    fireEvent.change(input, { target: { value: "globex" } });
    fireEvent.blur(input);
    expect(await screen.findByText("Extraction results")).toBeInTheDocument();

    await act(async () => resolveFirst(RULES));
    expect(screen.queryByText("Agent runs")).not.toBeInTheDocument();
  });

  it("shows the erasure empty state", async () => {
    getRetentionRules.mockResolvedValue(RULES);
    listErasureRequests.mockResolvedValue([]);
    render(<Retention active />);
    fireEvent.click(screen.getByText("Erasure requests"));
    expect(await screen.findByText("No erasure requests yet")).toBeInTheDocument();
  });
});
