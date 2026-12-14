import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Tables } from "@/components/documents/Tables";
import * as api from "@/lib/api/documents_tables";

vi.mock("@/lib/api/documents_tables", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_tables")>();
  return { ...actual, getTableStrategies: vi.fn(), extractTables: vi.fn() };
});

function renderView() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Tables active />
    </SWRConfig>,
  );
}

describe("Tables", () => {
  beforeEach(() => {
    vi.mocked(api.getTableStrategies).mockResolvedValue([
      { name: "geometry", available: true, description: "Text layer", detail: null, options: [] },
      { name: "ocr_layout", available: true, description: "OCR", detail: null, options: ["liteparse"] },
      { name: "vlm", available: false, description: "Vision", detail: "not deployed", options: ["minicpm-ocr-1.0"] },
    ]);
    vi.mocked(api.extractTables).mockResolvedValue({
      strategy: "geometry",
      filename: "statement.pdf",
      tables: [
        {
          page: 1,
          pages: [1, 2],
          bbox: [72, 100, 470, 160],
          header: ["Item", "Total"],
          rows: [["Blue widget", "1234.56"]],
          confidence: 0.92,
          strategy: "geometry",
        },
      ],
    });
  });

  it("uploads a document and previews the extracted table", async () => {
    const user = userEvent.setup();
    renderView();
    const file = new File(["%PDF-1.4"], "statement.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText("Document"), file);
    await user.type(screen.getByLabelText("Pages"), "1-2");
    await user.click(screen.getByLabelText("Normalize numbers (1 234,56 → 1234.56)"));
    await user.click(screen.getByRole("button", { name: /Extract tables/ }));

    await waitFor(() => expect(screen.getByText("Blue widget")).toBeInTheDocument());
    expect(api.extractTables).toHaveBeenCalledWith(
      file,
      expect.objectContaining({ strategy: "geometry", pages: "1-2", normalizeNumbers: true, mergePages: true }),
    );
    expect(screen.getByRole("columnheader", { name: "Item" })).toBeInTheDocument();
    expect(screen.getByText(/Pages 1, 2/)).toBeInTheDocument();
    expect(screen.getByText("Confidence 92%")).toBeInTheDocument();
  });

  it("keeps the vision strategy selectable for a custom model when the default is not deployed", async () => {
    const user = userEvent.setup();
    renderView();
    const file = new File(["%PDF-1.4"], "scan.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText("Document"), file);
    const option = await screen.findByRole("option", { name: /Vision model \(default model unavailable\)/ });
    expect(option).not.toBeDisabled();
    await user.selectOptions(screen.getByLabelText("Strategy"), "vlm");
    await user.type(screen.getByLabelText("Vision model"), "nuextract3");
    await user.click(screen.getByRole("button", { name: /Extract tables/ }));
    await waitFor(() =>
      expect(api.extractTables).toHaveBeenCalledWith(
        file,
        expect.objectContaining({ strategy: "vlm", model: "nuextract3" }),
      ),
    );
  });

  it("serializes a table to CSV and markdown", () => {
    const table = { header: ["Item", "Note"], rows: [["Blue, big", 'say "hi"'], ["a|b", ""]] };
    expect(api.tableToCsv(table)).toBe('Item,Note\n"Blue, big","say ""hi"""\na|b,\n');
    expect(api.tableToMarkdown(table)).toBe(
      "| Item | Note |\n| --- | --- |\n| Blue, big | say \"hi\" |\n| a\\|b |  |\n",
    );
  });

  it("loads an invoice from Try a sample and extracts its tables", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: true, status: 200, blob: async () => new Blob(["%PDF-1.4"]) })),
    );
    try {
      renderView();
      await user.click(screen.getByRole("button", { name: /Try a sample/ }));
      await user.click(screen.getByRole("menuitem", { name: /Facture fournisseur/ }));
      expect(await screen.findByText("invoice-fr-classic.pdf")).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /Extract tables/ }));
      await waitFor(() => expect(api.extractTables).toHaveBeenCalled());
      const sent = vi.mocked(api.extractTables).mock.calls.at(-1)![0];
      expect(sent).toBeInstanceOf(File);
      expect(sent.name).toBe("invoice-fr-classic.pdf");
      expect(sent.type).toBe("application/pdf");
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
