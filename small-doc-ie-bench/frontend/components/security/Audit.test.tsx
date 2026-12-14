import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Audit } from "@/components/security/Audit";
import { auditEventsToCsv, type AuditPage, type AuditSummary } from "@/lib/api/security_audit";

const listAuditEvents = vi.fn<() => Promise<AuditPage>>();
const getAuditSummary = vi.fn<() => Promise<AuditSummary>>();

vi.mock("@/lib/api/security_audit", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api/security_audit")>()),
  listAuditEvents: () => listAuditEvents(),
  getAuditSummary: () => getAuditSummary(),
}));

const SUMMARY: AuditSummary = {
  window: "24h",
  events: 1,
  blocked: 0,
  entities_detected: 3,
  entities_masked: 3,
  by_action: { anonymize: 1 },
  by_verdict: { masked: 1 },
  by_entity_type: { EMAIL: 2, PHONE: 1 },
};

const EVENT = {
  id: 7,
  created_at: "2026-12-14T09:00:00+00:00",
  api_key_id: null,
  action: "anonymize",
  verdict: "masked",
  entity_counts: { EMAIL: 2, PHONE: 1 },
  latency_ms: 14,
  input_chars: 512,
  request_id: "req-7",
  node_id: null,
};

describe("Audit", () => {
  beforeEach(() => {
    listAuditEvents.mockReset();
    getAuditSummary.mockReset();
  });

  it("explains where events come from when the log is empty", async () => {
    listAuditEvents.mockResolvedValue({ events: [], next_cursor: null, total: 0 });
    getAuditSummary.mockResolvedValue({ ...SUMMARY, events: 0, entities_masked: 0, entities_detected: 0 });
    render(<Audit active />);
    expect(await screen.findByText("No security events yet")).toBeInTheDocument();
  });

  it("renders an event row and masked-entity tile", async () => {
    listAuditEvents.mockResolvedValue({ events: [EVENT], next_cursor: null, total: 1 });
    getAuditSummary.mockResolvedValue(SUMMARY);
    render(<Audit active />);
    expect(await screen.findByText("EMAIL 2, PHONE 1")).toBeInTheDocument();
    expect(screen.getByText("14 ms")).toBeInTheDocument();
    expect(auditEventsToCsv([EVENT]).split("\r\n")[1]).toContain('"EMAIL:2 PHONE:1"');
    for (const action of ["gateway.chat", "redact.pdf", "verify", "retention.purge"]) {
      expect(screen.getByRole("option", { name: action })).toBeInTheDocument();
    }
    const gateway = { ...EVENT, action: "gateway.chat", latency_ms: 516, overhead_ms: 16 };
    expect(auditEventsToCsv([gateway]).split("\r\n")[1]).toContain('"516","16","512"');
  });

  it("advances one page per loaded cursor even when Next is clicked twice", async () => {
    listAuditEvents.mockResolvedValueOnce({ events: [EVENT], next_cursor: 7, total: 75 });
    listAuditEvents.mockReturnValue(new Promise(() => {}));
    getAuditSummary.mockResolvedValue(SUMMARY);
    render(<Audit active />);
    await screen.findByText("EMAIL 2, PHONE 1");
    const next = screen.getByLabelText("Next page");
    fireEvent.click(next);
    fireEvent.click(next);
    expect(screen.getByText("Page 2 of 3")).toBeInTheDocument();
  });

  it("drops the previous rows when a refresh fails", async () => {
    listAuditEvents.mockResolvedValueOnce({ events: [EVENT], next_cursor: null, total: 1 });
    listAuditEvents.mockRejectedValueOnce(new Error("audit store down"));
    getAuditSummary.mockResolvedValue(SUMMARY);
    render(<Audit active />);
    await screen.findByText("EMAIL 2, PHONE 1");
    fireEvent.click(screen.getByText("Fetch"));
    expect(await screen.findByText("audit store down")).toBeInTheDocument();
    expect(screen.queryByText("EMAIL 2, PHONE 1")).not.toBeInTheDocument();
  });
});
