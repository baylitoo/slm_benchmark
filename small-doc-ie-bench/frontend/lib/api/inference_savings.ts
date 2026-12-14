// Inference > Savings: recorded usage priced at an editable frontier price book.

import { request } from "./core";

export type SavingsWindow = "24h" | "7d" | "30d";
export type SavingsGroupBy = "model" | "key" | "day" | "surface";
export const SAVINGS_SURFACES = ["chat", "extract", "embed", "rerank", "decide", "agent"] as const;

export interface FrontierPrice {
  id: string;
  label: string;
  provider: string;
  unit: "tokens" | "requests";
  /** USD per 1M tokens (unit=tokens) or per 1k requests (unit=requests). */
  input_usd: number;
  output_usd: number;
  source: string;
  as_of: string;
}

export interface PriceBook {
  currency: string;
  /** 1 unit of `currency` = usd_per_unit USD. */
  usd_per_unit: number;
  fx_source: string;
  prices: FrontierPrice[];
  surface_map: Record<string, string | null>;
  deployment_map: Record<string, string>;
  self_hosted: { server_month: number; nodes: number };
  note: string;
}

export interface PriceBookView {
  persisted: boolean;
  book: PriceBook;
}

export interface SavingsAmounts {
  requests: number;
  priced_requests: number;
  estimated_requests: number;
  unpriced_requests: number;
  prompt_tokens: number;
  completion_tokens: number;
  frontier_cost: number;
  self_hosted_cost: number;
  savings: number;
}

export interface SavingsGroup extends SavingsAmounts {
  key: string;
  label: string;
  references: string[];
}

export interface SavingsReport {
  window: SavingsWindow;
  window_hours: number;
  group_by: SavingsGroupBy;
  currency: string;
  self_hosted_configured: boolean;
  totals: SavingsAmounts & { monthly_savings: number; annual_savings: number };
  groups: SavingsGroup[];
}

function query(window: SavingsWindow, groupBy: SavingsGroupBy): string {
  return `window=${encodeURIComponent(window)}&group_by=${encodeURIComponent(groupBy)}`;
}

export function getSavings(window: SavingsWindow, groupBy: SavingsGroupBy): Promise<SavingsReport> {
  return request<SavingsReport>(`/v1/inference/savings?${query(window, groupBy)}`);
}

export function getPricing(): Promise<PriceBookView> {
  return request<PriceBookView>("/v1/inference/pricing");
}

export function savePricing(book: PriceBook): Promise<PriceBookView> {
  return request<PriceBookView>("/v1/inference/pricing", {
    method: "PUT",
    body: JSON.stringify(book),
  });
}

export function resetPricing(): Promise<PriceBookView> {
  return request<PriceBookView>("/v1/inference/pricing", { method: "DELETE" });
}

/** The CSV report as text (fetched with the API key, unlike a plain link). */
export function getSavingsCsv(window: SavingsWindow, groupBy: SavingsGroupBy): Promise<string> {
  return request<string>(`/v1/inference/savings/report.csv?${query(window, groupBy)}`, {
    headers: { Accept: "text/csv" },
  });
}
