import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Parse } from "@/components/documents/Parse";
import * as parseApi from "@/lib/api/documents_parse";
import type { ParseResult, ParseStrategy } from "@/lib/api/documents_parse";

vi.mock("@/lib/api/documents_parse", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_parse")>();
  return { ...actual, listParseStrategies: vi.fn(), parseDocument: vi.fn() };
});

const STRATEGIES: ParseStrategy[] = [
  {
    id: "liteparse",
    label: "LiteParse (PDF text layer + OCR fallback)",
    description: "Reads the PDF text layer.",
    engine: "library",
    available: true,
    reason: null,
    accepts: [".pdf", ".txt"],
    outputs: { text: true, layout: true, markdown: "derived", confidence: false },
    default: true,
  },
  {
    id: "xiaomi",
    label: "Xiaomi-OCR (served VLM)",
    description: "A deployed vision model.",
    engine: "served_model",
    available: false,
    reason: "the 'xiaomi' OCR backend needs a live deployment of 'xiaomi-ocr-0'",
    accepts: [".pdf", ".png"],
    outputs: { text: true, layout: false, markdown: "native", confidence: false },
    default: false,
  },
];

const RESULT: ParseResult = {
  strategy: "liteparse",
  backend_version: "1:liteparse-2.4.0",
  page_count: 2,
  pages: [
    {
      page: 1,
      width: 612,
      height: 792,
      text: "Invoice INV-1",
      markdown: "## Invoice INV-1",
      blocks: [{ id: "b1", text: "Invoice INV-1", bbox: [72, 80, 200, 100], kind: "line", confidence: null }],
    },
    {
      page: 2,
      width: 612,
      height: 792,
      text: "Total due 120.00 EUR",
      markdown: "Total due 120.00 EUR",
      blocks: [{ id: "b2", text: "Total due 120.00 EUR", bbox: [72, 90, 220, 104], kind: "line", confidence: null }],
    },
  ],
  text: "Invoice INV-1\n\nTotal due 120.00 EUR",
  markdown: "## Invoice INV-1\n\nTotal due 120.00 EUR",
  latency_ms: 412,
  cache_hit: false,
  quality: { character_count: 33, block_count: 2, mean_confidence: null, low_quality: false, reasons: [] },
};

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <Parse active />
    </SWRConfig>,
  );
}

describe("Parse", () => {
  beforeEach(() => {
    vi.mocked(parseApi.listParseStrategies).mockResolvedValue(STRATEGIES);
    vi.mocked(parseApi.parseDocument).mockResolvedValue(RESULT);
  });

  it("disables unavailable strategies with their reason and renders a parse result", async () => {
    const user = userEvent.setup();
    renderPage();

    expect(await screen.findByText(/needs a live deployment of 'xiaomi-ocr-0'/)).toBeInTheDocument();

    const file = new File(["%PDF-1.4"], "invoice.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText("Document file"), file);
    const select = screen.getByLabelText("Strategy") as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe("liteparse"));
    expect((screen.getByRole("option", { name: /Xiaomi-OCR/ }) as HTMLOptionElement).disabled).toBe(true);

    await user.click(screen.getByRole("button", { name: /Run parse/ }));

    expect(parseApi.parseDocument).toHaveBeenCalledWith(file, { strategy: "liteparse", pages: "", language: "" });
    expect(await screen.findByText("412 ms")).toBeInTheDocument();
    expect(screen.getByText(/Invoice INV-1\s+Total due 120.00 EUR/)).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Page"), "2");
    await user.click(screen.getByRole("button", { name: "Blocks" }));
    expect(screen.getByText("72, 90, 220, 104")).toBeInTheDocument();
    expect(screen.queryByText("72, 80, 200, 100")).not.toBeInTheDocument();
  });

  it("drops a pending result when a different file is chosen mid-run", async () => {
    let finish: (value: ParseResult) => void = () => {};
    vi.mocked(parseApi.parseDocument).mockReturnValue(new Promise((resolve) => (finish = resolve)));
    const user = userEvent.setup();
    renderPage();
    await screen.findByText(/needs a live deployment/);

    await user.upload(screen.getByLabelText("Document file"), new File(["%PDF-1.4"], "a.pdf", { type: "application/pdf" }));
    await waitFor(() => expect((screen.getByLabelText("Strategy") as HTMLSelectElement).value).toBe("liteparse"));
    await user.click(screen.getByRole("button", { name: /Run parse/ }));
    await user.upload(screen.getByLabelText("Document file"), new File(["%PDF-1.4"], "b.pdf", { type: "application/pdf" }));
    finish(RESULT);

    await waitFor(() => expect(screen.getByRole("button", { name: /Run parse/ })).toBeEnabled());
    expect(screen.queryByText("412 ms")).not.toBeInTheDocument();
  });
});
