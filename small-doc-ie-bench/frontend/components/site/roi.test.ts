import { describe, expect, it } from "vitest";
import { computeRoi, DEFAULT_INPUTS, REFERENCE_PRICES, referencePriceEur, type RoiInputs } from "./roi";

const base: RoiInputs = {
  documentsPerMonth: 50_000,
  pagesPerDocument: 2,
  tokensPerPage: 1_500,
  outputTokensPerDocument: 400,
  inputPricePerMillion: 3,
  outputPricePerMillion: 15,
  serverCostPerMonth: 250,
  servers: 1,
};

describe("computeRoi", () => {
  it("prices the reference case by hand", () => {
    // in: 50k * 2 * 1500 = 150M tokens -> 450; out: 50k * 400 = 20M -> 300
    // per doc: (3000 * 3 + 400 * 15) / 1e6 = 0.015; break-even 250 / 0.015 = 16666.7 -> 16667
    const r = computeRoi(base);
    expect(r.inputTokensPerMonth).toBe(150_000_000);
    expect(r.outputTokensPerMonth).toBe(20_000_000);
    expect(r.frontierCostPerDocument).toBeCloseTo(0.015, 10);
    expect(r.frontierMonthly).toBeCloseTo(750, 6);
    expect(r.selfHostedMonthly).toBe(250);
    expect(r.monthlySavings).toBeCloseTo(500, 6);
    expect(r.annualSavings).toBeCloseTo(6_000, 6);
    expect(r.breakEvenDocuments).toBe(16_667);
  });

  it("reports negative savings below break-even and scales server count", () => {
    // per doc: (1 * 1000 * 2 + 200 * 10) / 1e6 = 0.004; 10k docs -> 40; servers 3 * 300 = 900
    const r = computeRoi({
      ...base,
      documentsPerMonth: 10_000,
      pagesPerDocument: 1,
      tokensPerPage: 1_000,
      outputTokensPerDocument: 200,
      inputPricePerMillion: 2,
      outputPricePerMillion: 10,
      serverCostPerMonth: 300,
      servers: 3,
    });
    expect(r.frontierMonthly).toBeCloseTo(40, 6);
    expect(r.selfHostedMonthly).toBe(900);
    expect(r.monthlySavings).toBeCloseTo(-860, 6);
    expect(r.breakEvenDocuments).toBe(225_000);
  });

  it("treats empty or negative inputs as zero and has no break-even at a zero API price", () => {
    const r = computeRoi({ ...base, inputPricePerMillion: Number.NaN, outputPricePerMillion: -5, servers: 2 });
    expect(r.frontierMonthly).toBe(0);
    expect(r.selfHostedMonthly).toBe(500);
    expect(r.breakEvenDocuments).toBeNull();
  });

  it("defaults use the price book's reference model, converted to EUR", () => {
    // claude-opus-5.5: 4 / 20 USD per 1M tokens at 1.082 USD per EUR
    expect(REFERENCE_PRICES.defaultId).toBe("claude-opus-5.5");
    expect(referencePriceEur("claude-opus-5.5")).toEqual({ input: 3.7, output: 18.48 });
    expect(referencePriceEur("gpt-5.4-mini")).toEqual({ input: 0.69, output: 4.16 });
    expect(DEFAULT_INPUTS).toEqual({ ...base, inputPricePerMillion: 3.7, outputPricePerMillion: 18.48 });
    expect(referencePriceEur("unknown")).toBeNull();
  });
});
