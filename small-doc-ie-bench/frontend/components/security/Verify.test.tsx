import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Verify } from "@/components/security/Verify";
import * as verifyApi from "@/lib/api/security_verify";
import type { VerifyResult } from "@/lib/api/security_verify";

vi.mock("@/lib/api/serving", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/serving")>();
  return {
    ...actual,
    getDeployments: vi.fn(async () => [
      { spec: { name: "lfm2.5-350m" }, state: "ready", endpoint: "http://n:8090/v1" },
      {
        spec: { name: "bge-reranker", launch: { runtime: "multi_vector" } },
        state: "ready",
        endpoint: "http://n:8091/v1",
      },
    ]),
    getStore: vi.fn(async () => []),
  };
});

vi.mock("@/lib/api/security_verify", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/security_verify")>();
  return { ...actual, verifyAnswer: vi.fn(), verifyExtraction: vi.fn() };
});

const SOURCE = "Le montant total TTC est de 1 250,00 EUR. Paiement sous 30 jours.";

const RESULT: VerifyResult = {
  claims: [
    {
      index: 0,
      text: "Paiement sous 30 jours.",
      start: 0,
      end: 23,
      verdict: "supported",
      score: 1,
      method: "lexical",
      evidence: [{ source_id: "source-1", quote: "Paiement sous 30 jours.", start: 42, end: 65 }],
    },
    {
      index: 1,
      text: "Le total est de 1 520,00 EUR.",
      start: 24,
      end: 53,
      verdict: "contradicted",
      score: 0.9,
      method: "lexical",
      evidence: [
        {
          source_id: "source-1",
          quote: "Le montant total TTC est de 1 250,00 EUR.",
          start: 0,
          end: 41,
        },
      ],
    },
  ],
  grounded_ratio: 0.5,
  counts: { supported: 1, contradicted: 1, unsupported: 0 },
  methods: ["lexical"],
};

function renderView() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Verify active />
    </SWRConfig>,
  );
}

describe("Verify", () => {
  beforeEach(() => {
    vi.mocked(verifyApi.verifyAnswer).mockReset().mockResolvedValue(RESULT);
  });

  it("colours claims by verdict and shows the evidence of the clicked claim", async () => {
    const user = userEvent.setup();
    renderView();
    await user.type(screen.getByLabelText("Answer"), "Paiement sous 30 jours. Le total est de 1 520,00 EUR.");
    await user.type(screen.getByLabelText("Source text"), SOURCE);
    await waitFor(() => expect(screen.getByRole("option", { name: "bge-reranker" })).toBeTruthy());
    await user.selectOptions(screen.getByLabelText("NLI model"), "bge-reranker");
    await user.click(screen.getByRole("button", { name: "Verify" }));

    expect(verifyApi.verifyAnswer).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "auto",
        nli_model: "bge-reranker",
        model: undefined,
        sources: [{ id: "source-1", text: SOURCE }],
      }),
    );
    const contradicted = await screen.findByRole("button", { name: "Le total est de 1 520,00 EUR." });
    expect(contradicted.getAttribute("data-verdict")).toBe("contradicted");
    expect(contradicted.className).toContain("rose");
    // The first non-supported claim is opened by default.
    expect(screen.getByText("Le montant total TTC est de 1 250,00 EUR.").tagName).toBe("MARK");

    await user.click(screen.getByRole("button", { name: "Paiement sous 30 jours." }));
    expect(screen.getByText("Paiement sous 30 jours.", { selector: "mark" })).toBeTruthy();
    expect(screen.getByText("50%")).toBeTruthy();
  });

  it("never reuses a source id after a source is removed", async () => {
    const user = userEvent.setup();
    renderView();
    await user.click(screen.getByRole("button", { name: "Add source" }));
    await user.click(screen.getAllByRole("button", { name: "Remove source" })[0]);
    await user.click(screen.getByRole("button", { name: "Add source" }));

    const ids = screen.getAllByLabelText("Source id").map((el) => (el as HTMLInputElement).value);
    expect(new Set(ids).size).toBe(ids.length);
  });
});
