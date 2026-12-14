// PII detection (GET/POST /v1/security/pii/*).

import { request } from "./core";

export type PiiAnalyzer = "regex" | "model";

export interface PiiEntityType {
  type: string;
  description: string;
}

export interface PiiAnalyzerInfo {
  id: PiiAnalyzer;
  label: string;
  types: PiiEntityType[];
}

export interface PiiGuardModel {
  name: string;
  model: string;
}

export interface PiiSpan {
  type: string;
  /** Code-point offsets into the analyzed text. */
  start: number;
  end: number;
  text: string;
  score: number;
  analyzer: PiiAnalyzer;
}

export interface PiiTextResult {
  index: number;
  spans: PiiSpan[];
  counts: Record<string, number>;
}

export interface PiiDetectRequest {
  text?: string;
  texts?: string[];
  entity_types?: string[];
  analyzers?: PiiAnalyzer[];
  model?: string;
  min_score?: number;
}

export interface PiiDetectResponse {
  results: PiiTextResult[];
  counts: Record<string, number>;
  analyzers: PiiAnalyzer[];
  model: string | null;
  latency_ms: number;
}

export function getPiiEntities(): Promise<{ analyzers: PiiAnalyzerInfo[] }> {
  return request("/v1/security/pii/entities");
}

export function getPiiModels(): Promise<{ models: PiiGuardModel[]; reason: string | null }> {
  return request("/v1/security/pii/models");
}

export function detectPii(body: PiiDetectRequest): Promise<PiiDetectResponse> {
  return request("/v1/security/pii/detect", { method: "POST", body: JSON.stringify(body) });
}
