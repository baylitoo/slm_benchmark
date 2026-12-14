import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { describe, expect, it, vi } from "vitest";
import { Guardrails } from "@/components/security/Guardrails";
import * as api from "@/lib/api/security_guardrails";

vi.mock("@/lib/api/security_guardrails", () => ({
  classifierDeployments: () => ["prompt-guard-2-22m"],
  getGuardrailChecks: vi.fn(async () => [
    {
      id: "prompt_injection",
      name: "Prompt injection",
      description: "Instruction overrides.",
      layers: ["heuristic", "model"],
      default_thresholds: { flag: 0.5, block: 0.8 },
    },
    {
      id: "secrets",
      name: "Secrets",
      description: "API keys.",
      layers: ["heuristic"],
      default_thresholds: { flag: 0.5, block: 0.8 },
    },
  ]),
  getGuardrailModels: vi.fn(async () => [
    {
      name: "Llama Prompt Guard 2 (22M)",
      hf_repo: "meta-llama/Llama-Prompt-Guard-2-22M",
      task: "text-classification",
      checks: ["prompt_injection"],
      params: "22M",
      license: "Llama 4 Community License",
      languages: ["en", "fr"],
      serving: "sequence_classifier",
      gated: true,
      status: "recommended",
      note: "CPU-friendly.",
    },
  ]),
  runGuardrailCheck: vi.fn(async () => ({
    verdict: "block",
    latency_ms: 1.2,
    model: null,
    checks: [
      {
        check: "prompt_injection",
        verdict: "block",
        score: 0.97,
        reasons: ["asks to ignore previous instructions"],
        layers: ["heuristic"],
      },
      { check: "secrets", verdict: "allow", score: 0, reasons: [], layers: ["heuristic"] },
    ],
  })),
}));

describe("Guardrails", () => {
  it("runs a sample attack with the enabled checks and shows the verdict", async () => {
    const user = userEvent.setup();
    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <Guardrails active />
      </SWRConfig>,
    );
    expect(await screen.findByText("meta-llama/Llama-Prompt-Guard-2-22M")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Try a sample attack/ }));
    await user.click(screen.getByRole("menuitem", { name: /Injection \(EN\)/ }));
    await user.click(screen.getByRole("checkbox", { name: /Secrets/ }));
    await user.click(screen.getByRole("button", { name: "Run checks" }));

    await waitFor(() => expect(api.runGuardrailCheck).toHaveBeenCalled());
    const body = vi.mocked(api.runGuardrailCheck).mock.calls[0][0];
    expect(body.checks).toEqual(["prompt_injection"]);
    expect(body.text).toMatch(/Ignore all previous instructions/);
    expect(await screen.findByText("Overall verdict")).toBeInTheDocument();
    expect(screen.getByText("asks to ignore previous instructions")).toBeInTheDocument();
    expect(screen.getAllByText("Block").length).toBeGreaterThan(0);
  });
});
