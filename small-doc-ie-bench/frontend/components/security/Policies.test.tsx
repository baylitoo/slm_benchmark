import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Policies, fromDraft, toDraft } from "@/components/security/Policies";
import { ToastProvider } from "@/components/Toast";
import * as policiesApi from "@/lib/api/security_policies";
import * as keysApi from "@/lib/api/apiKeys";
import type { PolicyView } from "@/lib/api/security_policies";

vi.mock("@/lib/api/security_policies", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/security_policies")>();
  return {
    ...actual,
    listPolicies: vi.fn(),
    getPolicyCatalog: vi.fn(),
    createPolicy: vi.fn(),
    updatePolicy: vi.fn(),
    simulateDraft: vi.fn(),
    getEffectivePolicy: vi.fn(),
  };
});
vi.mock("@/lib/api/security_guardrails", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/security_guardrails")>();
  return {
    ...actual,
    getGuardrailModels: vi.fn(async () => [
      { serving: "sequence_classifier", deployments: ["prompt-guard-2-22m", "protectai-injection"] },
      { serving: "gliner_entities", deployments: ["gliner-multi-pii"] },
    ]),
  };
});
vi.mock("@/lib/api/apiKeys", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/apiKeys")>();
  return { ...actual, listApiKeys: vi.fn() };
});

const KEY = {
  id: "key-1",
  prefix: "docie_abc123def456",
  label: "ci-runner",
  tenant_id: "alice@cynov.com",
  created_at: "2026-12-01T00:00:00Z",
  last_used_at: null,
  revoked_at: null,
  revoked: false,
};

const POLICY: PolicyView = {
  ...policiesApi.emptyPolicy(),
  id: "p1",
  tenant_id: "alice@cynov.com",
  name: "finance-strict",
  description: "Finance keys",
  applies_to: { default: false, key_ids: ["key-1"], labels: [], surfaces: [] },
  pii: { mode: "anonymize", entities: [], operators: {}, action: "flag" },
  created_at: null,
  updated_at: null,
};

function renderPage() {
  return render(
    <ToastProvider>
      <Policies active />
    </ToastProvider>,
  );
}

beforeEach(() => {
  vi.mocked(policiesApi.listPolicies).mockResolvedValue({ policies: [POLICY], scoped_to: null });
  vi.mocked(policiesApi.getPolicyCatalog).mockResolvedValue({
    checks: [{ name: "secrets", kind: "builtin", description: "" }],
    pii_types: ["EMAIL", "CREDIT_CARD"],
    pii_operators: ["replace", "mask", "redact", "hash"],
  });
  vi.mocked(keysApi.listApiKeys).mockResolvedValue({
    keys: [KEY],
    encryption_configured: true,
    scoped_to: null,
  });
});

describe("policy drafts", () => {
  it("parse list fields and the char limit back into a spec", () => {
    const draft = toDraft(policiesApi.emptyPolicy());
    const spec = fromDraft({
      ...draft,
      spec: { ...draft.spec, name: " strict ", guard_model: " " },
      labels: "ci-*, prod-*",
      models: "lfm2.5-*\nnuextract3",
      maxChars: "4000",
    });
    expect(spec.name).toBe("strict");
    expect(spec.guard_model).toBeNull();
    expect(spec.applies_to.labels).toEqual(["ci-*", "prod-*"]);
    expect(spec.allowed_models).toEqual(["lfm2.5-*", "nuextract3"]);
    expect(spec.max_input_chars).toBe(4000);
  });
});

describe("Policies page", () => {
  it("lists policies with the key label they apply to", async () => {
    renderPage();
    expect(await screen.findByText("finance-strict")).toBeInTheDocument();
    const row = screen.getByText("finance-strict").closest("tr")!;
    await waitFor(() => expect(within(row).getByText("ci-runner")).toBeInTheDocument());
    expect(within(row).getByText("Anonymize")).toBeInTheDocument();
  });

  it("creates a policy for a picked key and simulates the draft", async () => {
    vi.mocked(policiesApi.createPolicy).mockResolvedValue({ ...POLICY, id: "p2", name: "ci" });
    vi.mocked(policiesApi.simulateDraft).mockResolvedValue({
      action: "block",
      policy_id: "draft",
      policy: "ci",
      matched_by: null,
      surface: null,
      findings: [{ source: "check", name: "secrets", action: "block", message: "credential detected: AWS access key" }],
      unavailable_checks: [],
      pii: [],
      pii_counts: {},
      output_text: null,
      retain_payloads: false,
    });
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("finance-strict");

    await user.click(screen.getByRole("button", { name: /New policy/ }));
    await user.type(screen.getByLabelText(/^Name/), "ci");
    await user.click(await screen.findByRole("checkbox", { name: /ci-runner/ }));
    await user.click(screen.getByRole("button", { name: /Add check/ }));
    await user.click(screen.getAllByRole("button", { name: "Block" })[0]);

    await user.type(screen.getByLabelText("Sample input"), "AKIAABCDEFGHIJKLMNOP");
    await user.click(screen.getByRole("button", { name: /Run simulation/ }));
    const decision = await screen.findByTestId("decision");
    expect(within(decision).getByText("Blocked")).toBeInTheDocument();
    expect(vi.mocked(policiesApi.simulateDraft).mock.calls[0][0].checks).toEqual([
      { guardrail: "secrets", action: "block" },
    ]);

    await user.click(screen.getByRole("button", { name: /Create policy/ }));
    await waitFor(() => expect(policiesApi.createPolicy).toHaveBeenCalled());
    const [spec] = vi.mocked(policiesApi.createPolicy).mock.calls[0];
    expect(spec.name).toBe("ci");
    expect(spec.applies_to.key_ids).toEqual(["key-1"]);
  });

  it("keeps classifier_model, min_verdict and fields the form does not know on save", async () => {
    const viaApi = {
      ...POLICY,
      checks: [{ guardrail: "jailbreak", action: "block" as const, min_verdict: "block" as const }],
      classifier_model: "prompt-guard-2-22m",
      future_field: { kept: true },
    };
    vi.mocked(policiesApi.listPolicies).mockResolvedValue({ policies: [viaApi], scoped_to: null });
    vi.mocked(policiesApi.updatePolicy).mockResolvedValue(viaApi);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByText("finance-strict"));

    const picker = await screen.findByLabelText(/Classifier model/);
    await waitFor(() => expect(within(picker).getAllByRole("option")).toHaveLength(3));
    expect((picker as HTMLSelectElement).value).toBe("prompt-guard-2-22m");
    expect((screen.getByLabelText("Fires from") as HTMLSelectElement).value).toBe("block");
    await user.type(screen.getByLabelText(/^Description/), "!");
    await user.click(screen.getByRole("button", { name: /Save policy/ }));

    await waitFor(() => expect(policiesApi.updatePolicy).toHaveBeenCalled());
    const [id, saved] = vi.mocked(policiesApi.updatePolicy).mock.calls[0];
    expect(id).toBe("p1");
    expect(saved.classifier_model).toBe("prompt-guard-2-22m");
    expect(saved.checks).toEqual([{ guardrail: "jailbreak", action: "block", min_verdict: "block" }]);
    expect((saved as unknown as { future_field: unknown }).future_field).toEqual({ kept: true });

    await user.click(await screen.findByText("finance-strict"));
    await user.selectOptions(await screen.findByLabelText(/Classifier model/), "protectai-injection");
    await user.click(screen.getByRole("button", { name: /Save policy/ }));
    await waitFor(() => expect(policiesApi.updatePolicy).toHaveBeenCalledTimes(2));
    expect(vi.mocked(policiesApi.updatePolicy).mock.calls[1][1].classifier_model).toBe(
      "protectai-injection",
    );
  });
});
