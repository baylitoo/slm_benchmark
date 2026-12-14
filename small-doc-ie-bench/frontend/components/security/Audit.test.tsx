import { render, screen } from "@testing-library/react";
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
  });
});
