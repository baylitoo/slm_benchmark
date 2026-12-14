import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Embed } from "@/components/documents/Embed";
import * as embedApi from "@/lib/api/documents_embed";
import type { EmbedResult } from "@/lib/api/documents_embed";

vi.mock("@/lib/api/documents_embed", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_embed")>();
  return { ...actual, listEmbedModels: vi.fn(), embedDocuments: vi.fn() };
});

const RESULT: EmbedResult = {
  model: "embeddinggemma-2",
  modality: "text",
  strategy: "texts",
  dimensions: 3,
  latency_ms: 42,
  items: [
    { id: "item-1", source: { kind: "text" }, text: "Payment due within 30 days", vector: [0, 1, 0], norm: 1 },
    { id: "item-2", source: { kind: "text" }, text: "Invoice total 5400 EUR", vector: [1, 0, 0], norm: 1 },
  ],
};

describe("Embed", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(embedApi.listEmbedModels).mockResolvedValue([
      { name: "embeddinggemma-2", family: "embeddinggemma2", modality: "text", ready: true },
      { name: "colqwen2.5-v0.2", modality: "document", ready: true },
    ]);
  });

  it("badges models by modality, shows dims, and ranks items with the similarity probe", async () => {
    vi.mocked(embedApi.embedDocuments)
      .mockResolvedValueOnce(RESULT)
      .mockResolvedValueOnce({
        ...RESULT,
        items: [{ id: "item-1", source: { kind: "text" }, text: "total", vector: [0.9, 0.1, 0], norm: 1 }],
      });
    const user = userEvent.setup();
    render(<Embed active />);

    expect(await screen.findByRole("option", { name: /colqwen2\.5-v0\.2 · Document pages/ })).toBeInTheDocument();
    await user.type(screen.getByLabelText("Texts"), "Payment due within 30 days\nInvoice total 5400 EUR");
    await user.click(screen.getByRole("button", { name: /Compute embeddings/ }));

    await waitFor(() =>
      expect(embedApi.embedDocuments).toHaveBeenCalledWith({
        model: "embeddinggemma-2",
        texts: ["Payment due within 30 days", "Invoice total 5400 EUR"],
      }),
    );
    expect(await screen.findByText("Dimensions")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Query"), "invoice total");
    await user.click(screen.getByRole("button", { name: /Rank/ }));

    await screen.findByText("Similarity");
    const rows = screen.getAllByRole("row").slice(1);
    expect(within(rows[0]).getByText("Invoice total 5400 EUR")).toBeInTheDocument();
  });

  it("drops a probe's scores when a new result lands before the probe returns", async () => {
    let finishProbe: (value: EmbedResult) => void = () => {};
    const pendingProbe = new Promise<EmbedResult>((resolve) => {
      finishProbe = resolve;
    });
    const second: EmbedResult = {
      ...RESULT,
      items: [{ id: "item-9", source: { kind: "text" }, text: "Delivery address", vector: [0, 0, 1], norm: 1 }],
    };
    vi.mocked(embedApi.embedDocuments)
      .mockResolvedValueOnce(RESULT)
      .mockReturnValueOnce(pendingProbe)
      .mockResolvedValueOnce(second);
    const user = userEvent.setup();
    render(<Embed active />);

    await screen.findByRole("option", { name: /colqwen2\.5-v0\.2 · Document pages/ });
    await user.type(screen.getByLabelText("Texts"), "Payment due within 30 days");
    await user.click(screen.getByRole("button", { name: /Compute embeddings/ }));
    await screen.findByText("Dimensions");

    await user.type(screen.getByLabelText("Query"), "invoice total");
    await user.click(screen.getByRole("button", { name: /Rank/ }));
    await user.click(screen.getByRole("button", { name: /Compute embeddings/ }));
    await screen.findByText("Delivery address");

    finishProbe({ ...RESULT, items: [{ id: "q", source: { kind: "text" }, text: "q", vector: [1, 0, 0], norm: 1 }] });
    await waitFor(() => expect(screen.getByRole("button", { name: /Rank/ })).not.toBeDisabled());
    expect(screen.queryByText("Similarity")).not.toBeInTheDocument();
  });
});
