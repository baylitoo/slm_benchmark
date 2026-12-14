import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Classify } from "./Classify";
import * as api from "@/lib/api";
import * as classifyApi from "@/lib/api/documents_classify";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    getDeployments: vi.fn(),
    renderDocument: vi.fn(),
    fileToBase64: vi.fn(),
  };
});

vi.mock("@/lib/api/documents_classify", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_classify")>();
  return {
    ...actual,
    getClassifyPresets: vi.fn(),
    classifyDocument: vi.fn(),
    splitDocument: vi.fn(),
    downloadPdf: vi.fn(),
  };
});

const page = (n: number, top: string) => ({
  page: n,
  top,
  chars: 120,
  labels: [{ label: top, score: 0.9 }],
});

describe("Classify", () => {
  beforeEach(() => {
    vi.mocked(api.getDeployments).mockResolvedValue([]);
    vi.mocked(api.fileToBase64).mockResolvedValue("JVBERg==");
    vi.mocked(api.renderDocument).mockRejectedValue(new Error("no renderer"));
    vi.mocked(classifyApi.getClassifyPresets).mockResolvedValue([
      {
        id: "business-documents",
        name: "Business documents",
        labels: [{ name: "invoice" }, { name: "contract" }, { name: "other" }],
      },
    ]);
    vi.mocked(classifyApi.splitDocument).mockResolvedValue({
      backend: "rules",
      model: null,
      page_count: 3,
      pages: [page(1, "invoice"), page(2, "invoice"), page(3, "contract")],
      segments: [
        {
          start_page: 1,
          end_page: 2,
          label: "invoice",
          confidence: 0.9,
          reasons: ["first page"],
          filename: "bundle-01-invoice-p1-2.pdf",
          content_b64: "JVBERi0x",
        },
        {
          start_page: 3,
          end_page: 3,
          label: "contract",
          confidence: 0.8,
          reasons: ["type changes to contract"],
          filename: "bundle-02-contract-p3-3.pdf",
          content_b64: "JVBERi0y",
        },
      ],
      text_source: "pdf_text",
      notes: [],
    });
  });

  it("splits a bundle, colors the page strip per segment and downloads a part", async () => {
    const user = userEvent.setup();
    render(<Classify active />);

    await screen.findByDisplayValue("invoice");
    await user.click(screen.getByRole("button", { name: "Split a PDF bundle" }));
    await user.upload(
      screen.getByTestId("classify-file"),
      new File(["%PDF"], "bundle.pdf", { type: "application/pdf" }),
    );
    await user.click(screen.getByRole("button", { name: "Split bundle" }));

    await screen.findByText("2 document(s) in 3 page(s)");
    expect(vi.mocked(classifyApi.splitDocument).mock.calls[0][0]).toMatchObject({
      filename: "bundle.pdf",
      backend: "rules",
      download: true,
    });
    const tiles = screen.getByTestId("page-strip").children;
    expect(tiles).toHaveLength(3);
    // Pages 1-2 share the invoice's color; page 3 gets the next one.
    const tone = (i: number) => tiles[i].getAttribute("data-segment-tone");
    expect(tone(0)).toBe(tone(1));
    expect(tone(2)).not.toBe(tone(0));

    await user.click(screen.getAllByRole("button", { name: "Download" })[1]);
    await waitFor(() =>
      expect(classifyApi.downloadPdf).toHaveBeenCalledWith("JVBERi0y", "bundle-02-contract-p3-3.pdf"),
    );
  });

  it("ignores thumbnails from an earlier split that resolve late", async () => {
    type Render = Awaited<ReturnType<typeof api.renderDocument>>;
    let finishFirst: (value: Render) => void = () => {};
    vi.mocked(api.renderDocument).mockClear();
    vi.mocked(api.renderDocument)
      .mockReturnValueOnce(
        new Promise<Render>((resolve) => {
          finishFirst = resolve;
        }),
      )
      .mockReturnValueOnce(new Promise<Render>(() => {}));
    const user = userEvent.setup();
    render(<Classify active />);

    await screen.findByDisplayValue("invoice");
    await user.click(screen.getByRole("button", { name: "Split a PDF bundle" }));
    await user.upload(
      screen.getByTestId("classify-file"),
      new File(["%PDF"], "bundle.pdf", { type: "application/pdf" }),
    );
    await user.click(screen.getByRole("button", { name: "Split bundle" }));
    await screen.findByText("2 document(s) in 3 page(s)");
    await user.click(screen.getByRole("button", { name: "Split bundle" }));
    await waitFor(() => expect(api.renderDocument).toHaveBeenCalledTimes(2));

    finishFirst({ images: ["data:old1", "data:old2", "data:old3"] } as Render);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(screen.queryByAltText("Page 1")).toBeNull();
  });
});
