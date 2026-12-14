import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { EMPTY_DRAFT, Triggers, curlExamples, toPayload } from "@/components/workflows/Triggers";
import * as api from "@/lib/api/workflow_triggers";
import type { TriggerView } from "@/lib/api/workflow_triggers";

vi.mock("@/lib/api/workflow_triggers", () => ({
  listTriggers: vi.fn(),
  createTrigger: vi.fn(),
  updateTrigger: vi.fn(),
  deleteTrigger: vi.fn(),
  testTrigger: vi.fn(),
  rotateTriggerSecret: vi.fn(),
}));

const BUCKET: TriggerView = {
  id: "trg_bucket",
  tenant_id: "acme",
  name: "RustFS invoices",
  workflow: "invoice-intake",
  kind: "s3_watch",
  auth: "none",
  enabled: true,
  config: { bucket: "invoices", prefix: "in/" },
  input: {},
  has_secret: false,
  has_credential: true,
  hook_path: null,
  baseline_at: "2026-12-14T09:00:00Z",
  last_polled_at: "2026-12-14T09:01:00Z",
  last_fired_at: null,
  last_error: null,
  fire_count: 0,
  created_at: "2026-12-14T09:00:00Z",
  updated_at: "2026-12-14T09:00:00Z",
};

const HOOK: TriggerView = {
  ...BUCKET,
  id: "trg_hook",
  name: "Invoice inbox",
  kind: "webhook",
  auth: "hmac",
  config: {},
  has_secret: true,
  has_credential: false,
  hook_path: "/v1/workflows/hooks/trg_hook",
};

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Triggers active />
    </SWRConfig>,
  );
}

describe("Triggers", () => {
  beforeEach(() => {
    vi.mocked(api.listTriggers).mockResolvedValue({
      triggers: [BUCKET],
      encryption_configured: true,
      watch_roots: [],
      signature_header: "X-ADBI-Signature",
      timestamp_header: "X-ADBI-Timestamp",
    });
  });

  it("creates a signed webhook and shows its secret once with a signed curl", async () => {
    vi.mocked(api.createTrigger).mockResolvedValue({ trigger: HOOK, secret: "whsec_abc123" });
    renderPage();
    await waitFor(() => expect(screen.getByText("RustFS invoices")).toBeInTheDocument());
    expect(screen.getByText("s3://invoices/in/")).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /New trigger/ }));
    await user.type(screen.getByLabelText("Name"), "Invoice inbox");
    await user.type(screen.getByLabelText("Workflow"), "invoice-intake");
    await user.click(screen.getByRole("button", { name: "Create trigger" }));

    await waitFor(() =>
      expect(api.createTrigger).toHaveBeenCalledWith({
        name: "Invoice inbox",
        workflow: "invoice-intake",
        kind: "webhook",
        input: {},
        auth: "hmac",
      }),
    );
    expect(await screen.findByText(/It is not shown again/)).toBeInTheDocument();
    expect(screen.getAllByText(/SECRET="whsec_abc123"/).length).toBeGreaterThan(0);
  });

  it("builds payloads and curl commands", () => {
    expect(toPayload({ ...EMPTY_DRAFT, name: "x", workflow: "Bad Name" })).toMatch(/lowercase/);
    expect(
      toPayload({
        ...EMPTY_DRAFT,
        name: "Scanner",
        workflow: "invoice-intake",
        kind: "folder_watch",
        path: "/data/inbox",
        pattern: "*.pdf",
      }),
    ).toMatchObject({ kind: "folder_watch", config: { path: "/data/inbox", pattern: "*.pdf" } });

    const [json] = curlExamples(HOOK, "https://api.example.test");
    expect(json.code).toContain('URL="https://api.example.test/v1/workflows/hooks/trg_hook"');
    expect(json.code).toContain("openssl dgst -sha256 -hmac");
    expect(json.code).toContain("X-ADBI-Signature: sha256=$SIG");
    const [upload] = curlExamples({ ...HOOK, auth: "api_key" }, "https://api.example.test");
    expect(upload.code).toContain("X-API-Key: $ADBI_API_KEY");
  });
});
