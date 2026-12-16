import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  EMPTY_DRAFT,
  Triggers,
  curlExamples,
  sourceLabel,
  toPayload,
} from "@/components/workflows/Triggers";
import * as api from "@/lib/api/workflow_triggers";
import type { TriggerView } from "@/lib/api/workflow_triggers";

vi.mock("@/lib/api/workflow_triggers", () => ({
  listTriggers: vi.fn(),
  createTrigger: vi.fn(),
  updateTrigger: vi.fn(),
  deleteTrigger: vi.fn(),
  testTrigger: vi.fn(),
  testTriggerConnection: vi.fn(),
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

  it("tests a mailbox connection, then creates an IMAP trigger with its password", async () => {
    vi.mocked(api.testTriggerConnection).mockResolvedValue({
      ok: true,
      detail: "Signed in as ap@adbi.fr. INBOX holds 12 messages, 3 unseen.",
      event_ids: [],
      total: 12,
      new: 0,
      sample: [],
    });
    vi.mocked(api.createTrigger).mockResolvedValue({
      trigger: { ...BUCKET, id: "trg_mail", kind: "email_imap", name: "AP mailbox" },
      secret: null,
    });
    renderPage();
    await waitFor(() => expect(screen.getByText("RustFS invoices")).toBeInTheDocument());

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /New trigger/ }));
    await user.click(screen.getByRole("button", { name: "Email" }));
    await user.type(screen.getByLabelText("Name"), "AP mailbox");
    await user.type(screen.getByLabelText("Workflow"), "invoice-intake");
    await user.type(screen.getByLabelText("IMAP host"), "imap.acme.fr");
    await user.type(screen.getByLabelText("Username"), "ap@adbi.fr");
    await user.click(screen.getByRole("button", { name: "Test connection" }));
    expect(await screen.findByText("Password is required.")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Password"), "app-password");
    await user.type(screen.getByLabelText("Subject (regex)"), "facture");
    await user.click(screen.getByRole("button", { name: "Test connection" }));
    expect(await screen.findByText(/12 messages, 3 unseen/)).toBeInTheDocument();
    const config = {
      host: "imap.acme.fr",
      port: 993,
      security: "tls",
      username: "ap@adbi.fr",
      folder: "INBOX",
      from_pattern: "",
      subject_pattern: "facture",
      extensions: [".pdf"],
      max_size_mb: 25,
      post_action: "mark_seen",
      move_to: "",
      fire_existing: false,
    };
    expect(api.testTriggerConnection).toHaveBeenCalledWith({ config, password: "app-password" });

    await user.click(screen.getByRole("button", { name: "Create trigger" }));
    await waitFor(() =>
      expect(api.createTrigger).toHaveBeenCalledWith({
        name: "AP mailbox",
        workflow: "invoice-intake",
        kind: "email_imap",
        input: {},
        config,
        password: "app-password",
      }),
    );
  });

  it("builds a Microsoft 365 mailbox payload", () => {
    const draft = {
      ...EMPTY_DRAFT,
      name: "AP M365",
      workflow: "invoice-intake",
      kind: "email_graph" as const,
      graphTenant: "contoso.onmicrosoft.com",
      graphClientId: "66666666-7777-8888-9999-000000000000",
      graphMailbox: "ap@contoso.com",
    };
    expect(toPayload(draft)).toBe("Client secret is required.");
    const payload = toPayload({ ...draft, graphSecret: "s3cret" });
    expect(payload).toMatchObject({
      kind: "email_graph",
      client_secret: "s3cret",
      config: { mailbox: "ap@contoso.com", folder: "inbox", post_action: "mark_read" },
    });
    expect(payload).not.toHaveProperty("password");
    expect(
      sourceLabel({
        ...BUCKET,
        kind: "email_graph",
        config: { mailbox: "ap@contoso.com", folder: "inbox" },
      }),
    ).toBe("ap@contoso.com · Microsoft 365/inbox");
  });

  it("builds payloads and curl commands", () => {
    expect(
      toPayload({
        ...EMPTY_DRAFT,
        name: "AP",
        workflow: "invoice-intake",
        kind: "email_imap",
        imapHost: "imap.acme.fr",
        imapUser: "ap",
        imapPassword: "pw",
        postAction: "move",
      }),
    ).toBe("Choose the folder to move messages to.");
    expect(
      sourceLabel({
        ...BUCKET,
        kind: "email_imap",
        config: { host: "imap.acme.fr", username: "ap@adbi.fr", folder: "INBOX" },
      }),
    ).toBe("ap@adbi.fr · imap.acme.fr/INBOX");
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
