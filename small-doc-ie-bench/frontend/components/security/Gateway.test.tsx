import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Gateway, sdkSnippet } from "@/components/security/Gateway";
import * as api from "@/lib/api/security_gateway";

vi.mock("@/lib/api/security_gateway", async (importOriginal) => {
  const actual = await importOriginal<typeof api>();
  return {
    ...actual,
    listUpstreams: vi.fn(),
    createUpstream: vi.fn(),
    updateUpstream: vi.fn(),
    deleteUpstream: vi.fn(),
    dryRunUpstream: vi.fn(),
    gatewayChat: vi.fn(),
  };
});

const UPSTREAM: api.Upstream = {
  id: "u1",
  name: "claude",
  kind: "anthropic",
  base_url: "https://api.anthropic.com/v1",
  default_model: "claude-opus-5-5",
  allowed_models: [],
  drop_unsupported_params: true,
  has_api_key: true,
  api_key_hint: "…1234",
  created_at: null,
  updated_at: null,
};

function renderGateway() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Gateway active />
    </SWRConfig>,
  );
}

describe("Gateway", () => {
  beforeEach(() => {
    vi.mocked(api.listUpstreams).mockResolvedValue({
      upstreams: [UPSTREAM],
      encryption_configured: true,
      default_base_urls: { openai: "https://api.openai.com/v1" },
      guardrails_available: true,
    });
    vi.mocked(api.dryRunUpstream).mockResolvedValue({
      upstream: "claude",
      kind: "anthropic",
      model: "claude-opus-5-5",
      request: {
        method: "POST",
        url: "https://api.anthropic.com/v1/messages",
        headers: { "x-api-key": "***" },
        body: { messages: [{ role: "user", content: [{ type: "text", text: "Mail [EMAIL_1]" }] }] },
      },
      masked_counts: { EMAIL: 1 },
      masked_total: 1,
    });
    vi.mocked(api.gatewayChat).mockResolvedValue({
      id: "c1",
      model: "claude-opus-5-5",
      choices: [
        { index: 0, message: { role: "assistant", content: "Sent to jane.doe@acme.fr" }, finish_reason: "stop" },
      ],
      adbi_gateway: { upstream: "claude", model: "claude-opus-5-5", masked_counts: { EMAIL: 1 }, masked_total: 1 },
    });
  });

  it("shows the masked request next to the restored answer", async () => {
    const user = userEvent.setup();
    renderGateway();
    expect(await screen.findByText("…1234")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: /Send through gateway/ }));

    await waitFor(() => expect(api.gatewayChat).toHaveBeenCalled());
    const [name, body] = vi.mocked(api.gatewayChat).mock.calls[0];
    expect(name).toBe("claude");
    expect(body.adbi?.guardrails?.checks).toContain("prompt_injection");
    expect(screen.getByTestId("gw-sent").textContent).toBe("user: Mail [EMAIL_1]");
    expect(screen.getByTestId("gw-returned").textContent).toBe("Sent to jane.doe@acme.fr");
    expect(screen.getByTestId("gw-counts").textContent).toContain("EMAIL × 1");
  });

  it("points the SDK snippet at the gateway route", () => {
    const snippet = sdkSnippet("claude", "claude-opus-5-5");
    expect(snippet).toContain("/v1/security/gateway/claude");
    expect(snippet).toContain('model="claude-opus-5-5"');
  });
});
