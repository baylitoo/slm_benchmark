// Document Intelligence -- tables: detect and extract tables from a PDF/image.
import { API_BASE } from "../env";
import { authHeader } from "../apiKey";
import { ApiError, ApiUnavailable, detailOf, readBody, request, unauthorizedError } from "./core";

export type TableStrategy = "geometry" | "ocr_layout" | "vlm";

export interface TableStrategyInfo {
  name: TableStrategy;
  available: boolean;
  description: string;
  detail: string | null;
  options: string[];
}

export interface ExtractedTable {
  page: number;
  pages: number[];
  bbox: number[] | null;
  header: string[];
  rows: string[][];
  confidence: number;
  strategy: TableStrategy;
}

export interface TablesResponse {
  strategy: TableStrategy;
  filename: string;
  tables: ExtractedTable[];
}

export interface ExtractTablesOptions {
  strategy: TableStrategy;
  pages?: string;
  ocrBackend?: string;
  model?: string;
  mergePages?: boolean;
  normalizeNumbers?: boolean;
}

export function getTableStrategies(): Promise<TableStrategyInfo[]> {
  return request<TableStrategyInfo[]>("/v1/documents/tables/strategies");
}

export async function extractTables(file: File, opts: ExtractTablesOptions): Promise<TablesResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("strategy", opts.strategy);
  form.append("format", "json");
  if (opts.pages?.trim()) form.append("pages", opts.pages.trim());
  if (opts.ocrBackend) form.append("ocr_backend", opts.ocrBackend);
  if (opts.model?.trim()) form.append("model", opts.model.trim());
  form.append("merge_pages", String(opts.mergePages ?? true));
  form.append("normalize_numbers", String(opts.normalizeNumbers ?? false));
  let res: Response;
  try {
    // Raw fetch: request() forces a JSON content type, which breaks multipart.
    res = await fetch(`${API_BASE}/v1/documents/tables`, {
      method: "POST",
      body: form,
      headers: { Accept: "application/json", ...authHeader() },
    });
  } catch (e) {
    throw new ApiUnavailable(0, e instanceof Error ? e.message : "Network error");
  }
  const body = await readBody(res);
  if (res.ok) return body as TablesResponse;
  if (res.status === 401) throw unauthorizedError(body);
  if ((res.status === 404 || res.status === 501) && !res.headers.get("x-docie-error")) {
    throw new ApiUnavailable(res.status, detailOf(body, "Endpoint not available"));
  }
  throw new ApiError(res.status, detailOf(body, `Request failed (HTTP ${res.status})`));
}

function csvCell(value: string): string {
  return /[",\n\r]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

export function tableToCsv(table: Pick<ExtractedTable, "header" | "rows">): string {
  return [table.header, ...table.rows].map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
}

export function tableToMarkdown(table: Pick<ExtractedTable, "header" | "rows">): string {
  const line = (cells: string[]) => `| ${cells.map((c) => c.replace(/\|/g, "\\|")).join(" | ")} |`;
  return [line(table.header), line(table.header.map(() => "---")), ...table.rows.map(line)].join("\n") + "\n";
}
