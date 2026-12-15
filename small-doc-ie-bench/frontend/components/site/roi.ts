// Pure cost model behind the /platform/roi calculator. All money is in one
// currency (EUR in the UI); token prices are per 1M tokens.

export interface ReferencePrice {
  id: string;
  label: string;
  provider: string;
  inputUsd: number;
  outputUsd: number;
}

export const REFERENCE_PRICES = {
  asOf: "2026-12-14",
  usdPerEur: 1.082,
  defaultId: "claude-opus-5.5",
  models: [
    { id: "gpt-6.3-astra", label: "GPT-6.3 Astra", provider: "OpenAI", inputUsd: 8.0, outputUsd: 40.0 },
    { id: "gpt-5.4-mini", label: "GPT-5.4 mini", provider: "OpenAI", inputUsd: 0.75, outputUsd: 4.5 },
    { id: "gpt-5.4-nano", label: "GPT-5.4 nano", provider: "OpenAI", inputUsd: 0.2, outputUsd: 1.25 },
    { id: "text-embedding-3-small", label: "text-embedding-3-small", provider: "OpenAI", inputUsd: 0.02, outputUsd: 0 },
    { id: "text-embedding-3-large", label: "text-embedding-3-large", provider: "OpenAI", inputUsd: 0.13, outputUsd: 0 },
    { id: "claude-opus-5.5", label: "Claude Opus 5.5", provider: "Anthropic", inputUsd: 4.0, outputUsd: 20.0 },
    { id: "claude-sonnet-5.5", label: "Claude Sonnet 5.5", provider: "Anthropic", inputUsd: 2.0, outputUsd: 10.0 },
    { id: "claude-haiku-5.5", label: "Claude Haiku 5.5", provider: "Anthropic", inputUsd: 0.1, outputUsd: 0.5 },
  ] as ReferencePrice[],
} as const;

export const REFERENCE_PRICES_LABEL = `Reference list prices as of ${REFERENCE_PRICES.asOf}, edit to match your contract`;

/** A reference price in EUR per 1M tokens, at the price book's exchange rate. */
export function referencePriceEur(id: string): { input: number; output: number } | null {
  const price = REFERENCE_PRICES.models.find((m) => m.id === id);
  if (!price) return null;
  const eur = (usd: number) => Math.round((usd / REFERENCE_PRICES.usdPerEur) * 100) / 100;
  return { input: eur(price.inputUsd), output: eur(price.outputUsd) };
}

const DEFAULT_PRICE = referencePriceEur(REFERENCE_PRICES.defaultId)!;

export interface RoiInputs {
  documentsPerMonth: number;
  pagesPerDocument: number;
  tokensPerPage: number;
  outputTokensPerDocument: number;
  inputPricePerMillion: number;
  outputPricePerMillion: number;
  serverCostPerMonth: number;
  servers: number;
}

export interface RoiResult {
  inputTokensPerMonth: number;
  outputTokensPerMonth: number;
  frontierCostPerDocument: number;
  frontierMonthly: number;
  selfHostedMonthly: number;
  monthlySavings: number;
  annualSavings: number;
  /** Documents per month at which self-hosting costs the same; null when a document costs nothing on the API. */
  breakEvenDocuments: number | null;
}

export const DEFAULT_INPUTS: RoiInputs = {
  documentsPerMonth: 50_000,
  pagesPerDocument: 2,
  tokensPerPage: 1_500,
  outputTokensPerDocument: 400,
  inputPricePerMillion: DEFAULT_PRICE.input,
  outputPricePerMillion: DEFAULT_PRICE.output,
  serverCostPerMonth: 250,
  servers: 1,
};

/** Non-finite or negative values count as 0. */
export function sanitize(inputs: RoiInputs): RoiInputs {
  const out = { ...inputs };
  for (const key of Object.keys(out) as (keyof RoiInputs)[]) {
    const v = out[key];
    out[key] = Number.isFinite(v) && v > 0 ? v : 0;
  }
  return out;
}

export function frontierCostPerDocument(i: RoiInputs): number {
  const inputTokens = i.pagesPerDocument * i.tokensPerPage;
  return (inputTokens * i.inputPricePerMillion + i.outputTokensPerDocument * i.outputPricePerMillion) / 1_000_000;
}

export function computeRoi(raw: RoiInputs): RoiResult {
  const i = sanitize(raw);
  const perDoc = frontierCostPerDocument(i);
  const frontierMonthly = perDoc * i.documentsPerMonth;
  const selfHostedMonthly = i.serverCostPerMonth * i.servers;
  const monthlySavings = frontierMonthly - selfHostedMonthly;
  return {
    inputTokensPerMonth: i.documentsPerMonth * i.pagesPerDocument * i.tokensPerPage,
    outputTokensPerMonth: i.documentsPerMonth * i.outputTokensPerDocument,
    frontierCostPerDocument: perDoc,
    frontierMonthly,
    selfHostedMonthly,
    monthlySavings,
    annualSavings: monthlySavings * 12,
    breakEvenDocuments: perDoc > 0 ? Math.ceil(selfHostedMonthly / perDoc) : null,
  };
}
