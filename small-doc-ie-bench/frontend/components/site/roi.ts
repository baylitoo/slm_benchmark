// Pure cost model behind the /platform/roi calculator. All money is in one
// currency (EUR in the UI); token prices are per 1M tokens.

/** Reference list prices for a frontier-class API model, per 1M tokens. Edit to match your contract. */
export const REFERENCE_PRICES = {
  label: "Reference list prices, edit to match your contract",
  inputPerMillion: 3,
  outputPerMillion: 15,
} as const;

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
  inputPricePerMillion: REFERENCE_PRICES.inputPerMillion,
  outputPricePerMillion: REFERENCE_PRICES.outputPerMillion,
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
