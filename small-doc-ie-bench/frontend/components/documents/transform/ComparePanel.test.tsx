import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ComparePanel } from "./ComparePanel";
import * as transformApi from "@/lib/api/documents_transform";
import type { CompareResult } from "@/lib/api/documents_transform";

vi.mock("@/lib/api/documents_transform", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/documents_transform")>();
  return { ...actual, compareDocuments: vi.fn() };
});

const RESULT: CompareResult = {
  granularity: "paragraph",
  stats: { added: 0, removed: 0, changed: 1, unchanged: 1, similarity: 0.82 },
  rows: [
    {
      id: "h1",
      op: "equal",
      left: { text: "Services Agreement", start: 0, end: 18 },
      right: { text: "Services Agreement", start: 0, end: 18 },
      left_index: 0,
      right_index: 0,
      inline_left: [],
      inline_right: [],
    },
    {
      id: "h2",
      op: "changed",
      left: { text: "Fee EUR 12,000", start: 20, end: 34 },
      right: { text: "Fee EUR 15,000", start: 20, end: 34 },
      left_index: 1,
      right_index: 1,
      inline_left: [
        { text: "Fee EUR ", op: "equal" },
        { text: "12,000", op: "delete" },
      ],
      inline_right: [
        { text: "Fee EUR ", op: "equal" },
        { text: "15,000", op: "insert" },
      ],
    },
  ],
  changes: [
    {
      category: "amount",
      description: "Fee raised from EUR 12,000 to EUR 15,000",
      hunks: ["h2"],
      before: "EUR 12,000",
      after: "EUR 15,000",
    },
  ],
  latency_ms: 840,
  model: { model: "lfm2.5-350m", served_model: "lfm2.5-350m", served_by: null, context_length: 4096 },
  warnings: [],
};

describe("ComparePanel", () => {
  it("shows the side-by-side diff with highlights and the linked change list", async () => {
    vi.mocked(transformApi.compareDocuments).mockResolvedValue(RESULT);
    const user = userEvent.setup();
    render(<ComparePanel options={[{ value: "lfm2.5-350m", label: "lfm2.5-350m" }]} />);

    const [original, revised] = screen.getAllByPlaceholderText("Paste text here, or upload a file");
    await user.type(original, "Fee EUR 12,000");
    await user.type(revised, "Fee EUR 15,000");
    await user.click(screen.getByRole("button", { name: "Compare" }));

    expect(await screen.findByText("Fee raised from EUR 12,000 to EUR 15,000")).toBeInTheDocument();
    expect(screen.getByText("12,000", { selector: "[data-side=left]" })).toHaveClass("line-through");
    expect(screen.getByText("15,000", { selector: "[data-side=right]" })).toBeInTheDocument();
    expect(transformApi.compareDocuments).toHaveBeenCalledWith(
      { text: "Fee EUR 12,000" },
      { text: "Fee EUR 15,000" },
      { granularity: "paragraph", model: undefined },
    );

    await user.click(screen.getByRole("button", { name: "h2" }));
    expect(document.getElementById("hunk-h2")).toHaveClass("outline-accent");
  });
});
