import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Pii, segmentText } from "@/components/security/Pii";
import * as api from "@/lib/api/security_pii";

vi.mock("@/lib/api/security_pii", () => ({
  getPiiEntities: vi.fn(),
  getPiiModels: vi.fn(),
  detectPii: vi.fn(),
}));

describe("Pii", () => {
  beforeEach(() => {
    vi.mocked(api.getPiiEntities).mockResolvedValue({
      analyzers: [
        { id: "regex", label: "Pattern rules", types: [{ type: "EMAIL", description: "Email address" }] },
        { id: "model", label: "Encoder model", types: [{ type: "PERSON", description: "Person name" }] },
      ],
    });
    vi.mocked(api.getPiiModels).mockResolvedValue({ models: [], reason: "No encoder model is deployed." });
    vi.mocked(api.detectPii).mockResolvedValue({
      results: [
        {
          index: 0,
          spans: [{ type: "EMAIL", start: 8, end: 28, text: "marie.dupont@acme.fr", score: 1, analyzer: "regex" }],
          counts: { EMAIL: 1 },
        },
      ],
      counts: { EMAIL: 1 },
      analyzers: ["regex"],
      model: null,
      latency_ms: 3.2,
    });
  });

  it("disables the model analyzer without a deployed encoder and highlights detected spans", async () => {
    render(<Pii active />);
    expect(await screen.findByText("No encoder model is deployed.")).toBeInTheDocument();
    expect(screen.getByLabelText(/Encoder model/)).toBeDisabled();

    await userEvent.type(screen.getByLabelText("Text to analyze"), "Contact marie.dupont@acme.fr today");
    await userEvent.click(screen.getByRole("button", { name: /Detect/ }));

    await waitFor(() => expect(api.detectPii).toHaveBeenCalled());
    expect(vi.mocked(api.detectPii).mock.calls[0][0]).toMatchObject({ analyzers: ["regex"], model: undefined });
    const mark = await screen.findByTitle("EMAIL · 1.00");
    expect(mark.tagName).toBe("MARK");
    expect(mark).toHaveTextContent("marie.dupont@acme.fr");
  });

  it("slices highlights by code point, not UTF-16 unit", () => {
    const segs = segmentText("😀 a@b.fr", [
      { type: "EMAIL", start: 2, end: 8, text: "a@b.fr", score: 1, analyzer: "regex" },
    ]);
    expect(segs.map((s) => s.text)).toEqual(["😀 ", "a@b.fr"]);
  });
});
