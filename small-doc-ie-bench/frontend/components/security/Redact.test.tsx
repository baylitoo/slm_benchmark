import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Redact } from "@/components/security/Redact";
import * as api from "@/lib/api";
import * as redact from "@/lib/api/security_redact";
import type { RedactPreview } from "@/lib/api/security_redact";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    fileToBase64: vi.fn(async () => "JVBERi0="),
    renderDocument: vi.fn(async () => ({ images: ["data:image/png;base64,AA=="], pages: 1, total_pages: 1 })),
  };
});

vi.mock("@/lib/api/security_redact", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/security_redact")>();
  return {
    ...actual,
    previewRedaction: vi.fn(),
    applyRedaction: vi.fn(),
    pdfObjectUrl: vi.fn(() => "blob:redacted"),
  };
});

const PREVIEW: RedactPreview = {
  mode: "preview",
  burn_method: "redact",
  unread_pages: [],
  pages: [
    {
      page: 1,
      width: 595,
      height: 842,
      boxes: [
        { id: "p1-1", page: 1, type: "EMAIL", source: "regex", bbox: { x0: 100, y0: 120, x1: 240, y1: 133 } },
        { id: "p1-2", page: 1, type: "PHONE", source: "regex", bbox: { x0: 260, y0: 120, x1: 350, y1: 133 } },
      ],
    },
  ],
  report: { total: 2, by_type: { EMAIL: 1, PHONE: 1 }, pages: [], method: null, residual_words: null },
};

describe("Redact", () => {
  beforeEach(() => {
    vi.mocked(redact.previewRedaction).mockResolvedValue(PREVIEW);
    vi.mocked(redact.applyRedaction).mockResolvedValue({
      mode: "burn",
      filename: "sheet.redacted.pdf",
      pdf_b64: "JVBERi0=",
      report: { ...PREVIEW.report, total: 1, method: "redact", residual_words: 0 },
    });
  });

  it("previews boxes, lets a box be kept visible, and applies only the rest", async () => {
    const user = userEvent.setup();
    render(<Redact active />);
    const file = new File(["%PDF-"], "sheet.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText("PDF file"), file);
    await user.click(screen.getByRole("button", { name: /Detect personal data/ }));

    await waitFor(() => expect(screen.getByRole("button", { name: "PHONE p1-2" })).toBeTruthy());
    expect(api.renderDocument).toHaveBeenCalledWith("JVBERi0=", "sheet.pdf", 100, [1]);

    await user.click(screen.getByRole("button", { name: "PHONE p1-2" }));
    await user.click(screen.getByRole("button", { name: /Redact 1 regions/ }));

    await waitFor(() => expect(redact.applyRedaction).toHaveBeenCalled());
    const boxes = vi.mocked(redact.applyRedaction).mock.calls[0][2];
    expect(boxes.map((b) => b.id)).toEqual(["p1-1"]);
    expect(await screen.findByText("Download redacted PDF")).toBeTruthy();
  });

  it("discards detection results for a file that is no longer selected", async () => {
    let finish: (value: RedactPreview) => void = () => {};
    vi.mocked(redact.previewRedaction).mockReturnValueOnce(
      new Promise<RedactPreview>((resolve) => {
        finish = resolve;
      }),
    );
    const user = userEvent.setup();
    render(<Redact active />);
    const input = screen.getByLabelText("PDF file");
    await user.upload(input, new File(["%PDF-"], "a.pdf", { type: "application/pdf" }));
    await user.click(screen.getByRole("button", { name: /Detect personal data/ }));
    await waitFor(() => expect(redact.previewRedaction).toHaveBeenCalled());

    await user.upload(input, new File(["%PDF-"], "b.pdf", { type: "application/pdf" }));
    finish(PREVIEW);
    await waitFor(() => expect(screen.getByRole("button", { name: /Detect personal data/ })).not.toBeDisabled());
    expect(screen.queryByRole("button", { name: "PHONE p1-2" })).toBeNull();
  });
});
