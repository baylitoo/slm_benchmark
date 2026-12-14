import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Savings } from "@/components/inference/Savings";
import * as savingsApi from "@/lib/api/inference_savings";
import type { PriceBookView, SavingsReport } from "@/lib/api/inference_savings";

vi.mock("@/lib/api/inference_savings", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api/inference_savings")>();
  return {
    ...actual,
    getSavings: vi.fn(),
    getPricing: vi.fn(),
    savePricing: vi.fn(),
    resetPricing: vi.fn(),
    getSavingsCsv: vi.fn(),
  };
});

const pricing: PriceBookView = {
  persisted: false,
  book: {
    currency: "EUR",
    usd_per_unit: 1.082,
    fx_source: "ECB",
    prices: [
      {
        id: "gpt-5.4-mini",
        label: "GPT-5.4 mini",
        provider: "OpenAI",
        unit: "tokens",
        input_usd: 0.75,
        output_usd: 4.5,
        source: "https://developers.openai.com/api/docs/pricing",
        as_of: "2026-12-14",
      },
    ],
    surface_map: { chat: "gpt-5.4-mini" },
    deployment_map: {},
    self_hosted: { server_month: 0, nodes: 1 },
    note: "",
  },
};

const amounts = {
  requests: 120,
  priced_requests: 120,
  estimated_requests: 4,
  unpriced_requests: 0,
  prompt_tokens: 50_000,
  completion_tokens: 9_000,
  frontier_cost: 12.5,
  self_hosted_cost: 0,
  savings: 12.5,
};

const report: SavingsReport = {
  window: "30d",
  window_hours: 720,
  group_by: "model",
  currency: "EUR",
  self_hosted_configured: false,
  totals: { ...amounts, monthly_savings: 12.67, annual_savings: 152.08 },
  groups: [{ key: "lfm2.5-350m", label: "lfm2.5-350m", references: ["GPT-5.4 mini"], ...amounts }],
};

describe("Savings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(savingsApi.getSavings).mockResolvedValue(report);
    vi.mocked(savingsApi.getPricing).mockResolvedValue(pricing);
  });

  it("renders totals, the per-model row and the server-cost hint", async () => {
    render(<Savings active />);
    expect(await screen.findAllByText("lfm2.5-350m")).not.toHaveLength(0);
    expect(screen.getAllByText(/12[.,]50/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Set your server cost per month/)).toBeInTheDocument();
    expect(savingsApi.getSavings).toHaveBeenCalledWith("30d", "model");
  });

  it("does not fetch while inactive", () => {
    render(<Savings active={false} />);
    expect(savingsApi.getSavings).not.toHaveBeenCalled();
  });

  it("saves an edited server cost and refreshes the report", async () => {
    vi.mocked(savingsApi.savePricing).mockImplementation(async (book) => ({
      persisted: true,
      book,
    }));
    render(<Savings active />);
    const input = await screen.findByLabelText("Server cost per month");
    await userEvent.clear(input);
    await userEvent.type(input, "120");
    await userEvent.click(screen.getByRole("button", { name: /Save prices/ }));
    await waitFor(() => expect(savingsApi.savePricing).toHaveBeenCalledTimes(1));
    const saved = vi.mocked(savingsApi.savePricing).mock.calls[0][0];
    expect(saved.self_hosted.server_month).toBe(120);
    await waitFor(() => expect(savingsApi.getSavings).toHaveBeenCalledTimes(2));
  });

  it("keeps unsaved price edits when the report window changes", async () => {
    render(<Savings active />);
    const input = await screen.findByLabelText("Server cost per month");
    await userEvent.clear(input);
    await userEvent.type(input, "120");
    await userEvent.click(screen.getByRole("button", { name: "7 days" }));
    await waitFor(() => expect(savingsApi.getSavings).toHaveBeenCalledWith("7d", "model"));
    expect(screen.getByLabelText("Server cost per month")).toHaveValue(120);
    expect(savingsApi.getPricing).toHaveBeenCalledTimes(1);
  });

  it("shows request units and survives a malformed source URL", async () => {
    const perRequest = {
      ...pricing.book.prices[0],
      id: "ocr-api",
      label: "OCR API",
      unit: "requests" as const,
      source: "https://",
    };
    vi.mocked(savingsApi.getPricing).mockResolvedValue({
      ...pricing,
      book: { ...pricing.book, prices: [perRequest] },
    });
    render(<Savings active />);
    expect(await screen.findByText("per 1k requests")).toBeInTheDocument();
    expect(screen.queryByLabelText("OCR API output price")).not.toBeInTheDocument();
    expect(screen.getByText("https://")).toBeInTheDocument();
  });
});
