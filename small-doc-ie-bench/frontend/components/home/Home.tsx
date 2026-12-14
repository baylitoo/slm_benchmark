"use client";

import { useEffect, useRef } from "react";
import { ArrowRight, Check, FileSearch, ScanEye, Server, Workflow, type LucideIcon } from "lucide-react";
import { StatRow, StatTile } from "../patterns/StatTile";
import { Badge, type BadgeTone } from "../ui";
import { PRODUCTS, type ProductId } from "@/lib/products";
import { BRAND } from "@/lib/brand";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { getHomeSummary, type HomeSummary } from "@/lib/api/home";
import type { SectionId } from "../shell/nav";
import type { OnNavigate } from "../shell/types";

const CAPABILITIES: Record<ProductId, string[]> = {
  inference: [
    "OpenAI-compatible serving across your own nodes",
    "Agents, routing policies and evaluators",
    "Benchmarks on your documents",
  ],
  documents: [
    "Parse PDFs and scans with OCR",
    "Chunk and embed for retrieval",
    "Schema-driven extraction with review",
  ],
  security: [
    "Detect and anonymize personal data",
    "Guardrails on every prompt",
    "Audit log of every decision",
  ],
  workflows: [
    "Chain document and model steps",
    "Schedules for recurring jobs",
    "Every run traced step by step",
  ],
};

interface QuickStart {
  label: string;
  description: string;
  icon: LucideIcon;
  section: SectionId;
  view: string;
}

const QUICK_STARTS: QuickStart[] = [
  { label: "Parse a PDF", description: "Turn a document into clean text and layout.", icon: FileSearch, section: "documents", view: "parse" },
  { label: "Detect PII", description: "Find names, emails and IDs in any text.", icon: ScanEye, section: "security", view: "pii" },
  { label: "Build a workflow", description: "Chain steps into a repeatable pipeline.", icon: Workflow, section: "workflows", view: "builder" },
  { label: "Deploy a model", description: "Pick a small model and serve it in minutes.", icon: Server, section: "deploy", view: "catalog" },
];

type Translate = (m: string, v?: Record<string, string | number>) => string;

function productStatus(
  id: ProductId,
  summary: HomeSummary | null,
  loading: boolean,
  t: Translate,
): { tone: BadgeTone; text: string } {
  if (loading && !summary) return { tone: "neutral", text: t("Checking…") };
  if (id === "inference") {
    const d = summary?.deployments;
    const n = summary?.nodes;
    if (!d && !n) return { tone: "neutral", text: t("Status unavailable") };
    const parts: string[] = [];
    if (d) parts.push(t(d.live === 1 ? "{count} live deployment" : "{count} live deployments", { count: d.live }));
    if (n) parts.push(t("{online}/{total} nodes online", { online: n.online, total: n.total }));
    return { tone: (d?.live ?? 0) > 0 ? "ok" : "neutral", text: parts.join(" · ") };
  }
  if (summary?.products?.includes(id)) return { tone: "ok", text: t("Ready") };
  return { tone: "neutral", text: t("Status unavailable") };
}

const DASH = "—";

/** Platform home: positioning, live platform stats, the product lines and quick starts. */
export function Home({ onNavigate, active = true }: { onNavigate: OnNavigate; active?: boolean }) {
  const { t } = useI18n();
  const { data: summary, loading, reload } = useAsync("platform-home-summary", getHomeSummary);
  // Home stays mounted while hidden; refresh the live numbers each time it is shown again.
  const wasActive = useRef(active);
  useEffect(() => {
    if (active && !wasActive.current) reload();
    wasActive.current = active;
  }, [active, reload]);

  const deployments = summary?.deployments;
  const nodes = summary?.nodes;
  const requests = summary?.requests24h;
  const missing = loading ? t("Checking…") : t("Not available");

  return (
    <div className="space-y-6">
      <header>
        <p className="text-xs font-medium text-accent">{BRAND.company}</p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight text-foreground">
          {t("Welcome to {platform}", { platform: BRAND.platform })}
        </h1>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          {t("Self-hosted small models for documents, security and automation.")}
        </p>
      </header>

      <section aria-label={t("Platform stats")}>
        <StatRow>
          <StatTile
            label="Active deployments"
            value={deployments ? deployments.live : DASH}
            detail={deployments ? t("{total} deployed in total", { total: deployments.total }) : missing}
          />
          <StatTile
            label="Serving nodes"
            value={nodes ? `${nodes.online}/${nodes.total}` : DASH}
            detail={nodes ? t("Online / registered") : missing}
          />
          <StatTile
            label="Requests (24h)"
            value={requests != null ? requests.toLocaleString() : DASH}
            detail={requests != null ? t("Across every deployment") : missing}
          />
        </StatRow>
      </section>

      <div className="grid gap-6 lg:grid-cols-3">
        <section aria-labelledby="home-products" className="lg:col-span-2">
          <h2 id="home-products" className="mb-3 text-sm font-semibold text-foreground">
            {t("Products")}
          </h2>
          <ul className="grid gap-3 sm:grid-cols-2">
            {PRODUCTS.map((p) => {
              const Icon = p.icon;
              const status = productStatus(p.id, summary, loading, t);
              return (
                <li key={p.id}>
                  <button
                    type="button"
                    data-testid={`product-${p.id}`}
                    onClick={() => onNavigate(p.home as SectionId)}
                    className="group flex h-full w-full flex-col rounded-lg border border-border bg-card p-5 text-left transition hover:border-accent/50 hover:shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <span className="flex h-9 w-9 items-center justify-center rounded-md bg-accent/10 text-accent">
                        <Icon className="h-5 w-5" aria-hidden />
                      </span>
                      <ArrowRight
                        className="h-4 w-4 text-muted-foreground opacity-0 transition group-hover:translate-x-0.5 group-hover:opacity-100"
                        aria-hidden
                      />
                    </div>
                    <p className="mt-3 font-semibold text-foreground">{t(p.name)}</p>
                    <p className="mt-1 text-sm text-muted-foreground">{t(p.tagline)}</p>
                    <ul className="mt-3 space-y-1.5">
                      {CAPABILITIES[p.id].map((c) => (
                        <li key={c} className="flex items-start gap-2 text-sm text-foreground">
                          <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" aria-hidden />
                          <span>{t(c)}</span>
                        </li>
                      ))}
                    </ul>
                    <div className="mt-auto pt-4">
                      <Badge tone={status.tone}>{status.text}</Badge>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        </section>

        <section aria-labelledby="home-quickstarts">
          <h2 id="home-quickstarts" className="mb-3 text-sm font-semibold text-foreground">
            {t("Quick starts")}
          </h2>
          <ul className="divide-y divide-border overflow-hidden rounded-lg border border-border bg-card">
            {QUICK_STARTS.map((q) => {
              const Icon = q.icon;
              return (
                <li key={q.label}>
                  <button
                    type="button"
                    onClick={() => onNavigate(q.section, q.view)}
                    className="group flex w-full items-center gap-3 px-4 py-3 text-left transition hover:bg-muted/60 focus-visible:bg-muted/60 focus-visible:outline-none"
                  >
                    <Icon className="h-4 w-4 shrink-0 text-accent" aria-hidden />
                    <span className="min-w-0 flex-1">
                      <span className="block text-sm font-medium text-foreground">{t(q.label)}</span>
                      <span className="block truncate text-xs text-muted-foreground">{t(q.description)}</span>
                    </span>
                    <ArrowRight
                      className="h-4 w-4 shrink-0 text-muted-foreground transition group-hover:translate-x-0.5 group-hover:text-foreground"
                      aria-hidden
                    />
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      </div>
    </div>
  );
}
