import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Connectors, fromDraft, toDraft } from "@/components/workflows/Connectors";
import { ToastProvider } from "@/components/Toast";
import * as api from "@/lib/api/workflow_connectors";
import type { ConnectorView } from "@/lib/api/workflow_connectors";

vi.mock("@/lib/api/workflow_connectors", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/workflow_connectors")>();
  return {
    ...actual,
    listConnectors: vi.fn(),
    listDeliveries: vi.fn(),
    createConnector: vi.fn(),
    updateConnector: vi.fn(),
    testConnector: vi.fn(),
  };
});

const HOOK: ConnectorView = {
  name: "erp-hook",
  kind: "webhook",
  description: "ERP intake",
  config: { url: "https://erp.example.com/hooks/in", headers: { "X-Team": "finance" }, max_attempts: 3, timeout_seconds: 10 },
  secrets_set: ["signing_secret"],
  last_status: null,
  last_delivery_at: null,
  created_at: "2026-12-14T09:00:00+00:00",
  updated_at: "2026-12-14T09:00:00+00:00",
};

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <ToastProvider>
        <Connectors active />
      </ToastProvider>
    </SWRConfig>,
  );
}

describe("Connectors", () => {
  beforeEach(() => {
    vi.mocked(api.listConnectors).mockResolvedValue({
      connectors: [HOOK],
      encryption_configured: true,
      secret_fields: { webhook: ["signing_secret"], s3: ["secret_access_key"], email: ["password"] },
      template_variables: ["date", "run_id", "workflow"],
    });
    vi.mocked(api.listDeliveries).mockResolvedValue([]);
  });

  it("lists connectors and runs a test delivery", async () => {
    vi.mocked(api.testConnector).mockResolvedValue({
      delivery_id: "dlv_1",
      status: "succeeded",
      attempts: 1,
      target: "https://erp.example.com/hooks/in",
      response_status: 204,
      bytes: 412,
      sha256: null,
      duration_ms: 38,
      error: null,
    });
    renderPage();
    expect(await screen.findByText("erp-hook")).toBeInTheDocument();
    expect(screen.getByText("erp.example.com/hooks/in")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Send a test to erp-hook" }));
    await waitFor(() => expect(api.testConnector).toHaveBeenCalledWith("erp-hook"));
    expect(await screen.findByText("Test delivery to erp-hook succeeded")).toBeInTheDocument();
  });

  it("keeps a stored secret when editing with the secret left blank", async () => {
    vi.mocked(api.updateConnector).mockResolvedValue(HOOK);
    renderPage();
    await userEvent.click(await screen.findByRole("button", { name: "Edit erp-hook" }));
    const url = screen.getByLabelText(/^URL/);
    await userEvent.clear(url);
    await userEvent.type(url, "https://erp.example.com/v2");
    expect(screen.getByLabelText("Signing secret")).toHaveAttribute(
      "placeholder",
      "Stored — leave blank to keep",
    );
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.updateConnector).toHaveBeenCalled());
    const [name, body] = vi.mocked(api.updateConnector).mock.calls[0];
    expect(name).toBe("erp-hook");
    expect(body.secrets).toEqual({});
    expect(body.clear_secrets).toEqual([]);
    expect(body.config).toMatchObject({ url: "https://erp.example.com/v2", headers: { "X-Team": "finance" } });
  });
});

describe("fromDraft", () => {
  it("splits email recipients and only sends a typed secret", () => {
    const draft = {
      ...toDraft({ ...HOOK, kind: "email", config: {}, secrets_set: [] }),
      host: "smtp.example.com",
      from_address: "bot@example.com",
      to: "a@example.com; b@example.com",
      secret: "smtp-pass",
    };
    const { config, secrets } = fromDraft(draft);
    expect(config.to).toEqual(["a@example.com", "b@example.com"]);
    expect(secrets).toEqual({ password: "smtp-pass" });
  });

  it("sends a webhook Authorization header as a secret, not a plain header", () => {
    const draft = { ...toDraft(HOOK), headers: "", authorization: "Bearer erp-token" };
    const { config, secrets } = fromDraft(draft);
    expect(config.headers).toEqual({});
    expect(secrets).toEqual({ authorization: "Bearer erp-token" });
  });
});
