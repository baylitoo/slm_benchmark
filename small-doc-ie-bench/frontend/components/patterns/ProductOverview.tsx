"use client";

import { useEffect, useState } from "react";
import {
  ArrowRight,
  Check,
  Coins,
  Copy,
  KeyRound,
  ServerCog,
  ShieldCheck,
  type LucideIcon,
} from "lucide-react";
import { Badge, Button, Card } from "../ui";
import { API_BASE } from "@/lib/env";
import { BRAND } from "@/lib/brand";
import { listPlatformProducts } from "@/lib/api/platform";
import { useI18n } from "@/lib/i18n";
import type { ProductId } from "@/lib/products";
import type { SectionId } from "../shell/nav";
import type { OnNavigate } from "../shell/types";

export interface OverviewTarget {
  label: string;
  section: SectionId;
  view?: string;
}

export interface OverviewCapability {
  title: string;
  description: string;
  icon: LucideIcon;
  section: SectionId;
  view?: string;
}

export interface OverviewStep {
  title: string;
  description: string;
}

export interface OverviewPipeline {
  title: string;
  steps: string[];
}

export interface ProductOverviewConfig {
  productId: ProductId;
  name: string;
  valueProp: string;
  icon: LucideIcon;
  primary: OverviewTarget;
  secondary: OverviewTarget;
  capabilities: OverviewCapability[];
  steps: OverviewStep[];
  pipelines?: OverviewPipeline[];
  api: {
    /** Fallback when the product manifest is unreachable. */
    prefix: string;
    method: "GET" | "POST";
    path: string;
    description: string;
    /** curl body lines after the auth header, already shell-escaped. */
    args: string[];
  };
}

const ON_PREM_POINTS: { icon: LucideIcon; title: string; description: string }[] = [
  {
    icon: ServerCog,
    title: "Data stays on your servers",
    description: "Documents and prompts never leave your infrastructure.",
  },
  {
    icon: KeyRound,
    title: "Metered per API key",
    description: "Every request is attributed to a key, so usage maps to a team or client.",
  },
  {
    icon: Coins,
    title: "Lower cost at volume",
    description: "Small models cost less than frontier APIs for simple, high-volume tasks.",
  },
];

export function curlExample(api: ProductOverviewConfig["api"], base: string = API_BASE): string {
  const lines = [
    `curl -X ${api.method} "${base}${api.path}"`,
    `-H "X-API-Key: $ADBI_API_KEY"`,
    ...api.args,
  ];
  return lines.map((l, i) => (i === 0 ? l : `  ${l}`)).join(" \\\n");
}

/** A product's front door: hero, capabilities, how it works, API, on-prem note. */
export function ProductOverview({
  config,
  active,
  onNavigate,
}: {
  config: ProductOverviewConfig;
  active: boolean;
  onNavigate: OnNavigate;
}) {
  const { t } = useI18n();
  const [prefix, setPrefix] = useState(config.api.prefix);
  const [copied, setCopied] = useState(false);
  const Icon = config.icon;
  const curl = curlExample(config.api);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    listPlatformProducts()
      .then((products) => {
        const match = products.find((p) => p.id === config.productId);
        if (!cancelled && match) setPrefix(match.api_prefix);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [active, config.productId]);

  const go = (target: { section: SectionId; view?: string }) => onNavigate(target.section, target.view);

  const copy = () => {
    void navigator.clipboard
      ?.writeText(curl)
      .then(() => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
      })
      .catch(() => {});
  };

  return (
    <div className="space-y-8">
      <section className="rounded-lg border border-border bg-card p-6 shadow-card sm:p-8">
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
          <span className="grid h-7 w-7 place-items-center rounded-md bg-accent/10 text-accent">
            <Icon className="h-4 w-4" aria-hidden />
          </span>
          {t(BRAND.platform)}
        </div>
        <h1 className="mt-4 text-2xl font-semibold tracking-tight text-foreground">{t(config.name)}</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">{t(config.valueProp)}</p>
        <div className="mt-6 flex flex-wrap gap-2">
          <Button onClick={() => go(config.primary)}>
            {t(config.primary.label)}
            <ArrowRight className="h-4 w-4" aria-hidden />
          </Button>
          <Button variant="secondary" onClick={() => go(config.secondary)}>
            {t(config.secondary.label)}
          </Button>
        </div>
      </section>

      <section aria-labelledby="overview-capabilities">
        <h2 id="overview-capabilities" className="mb-3 text-sm font-semibold text-foreground">
          {t("Capabilities")}
        </h2>
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {config.capabilities.map((cap) => {
            const CapIcon = cap.icon;
            return (
              <li key={cap.title}>
                <Card className="flex h-full flex-col transition hover:border-accent/40" bodyClassName="flex flex-1 flex-col">
                  <span className="grid h-9 w-9 place-items-center rounded-lg bg-accent/10 text-accent">
                    <CapIcon className="h-4 w-4" aria-hidden />
                  </span>
                  <h3 className="mt-3 font-semibold text-foreground">{t(cap.title)}</h3>
                  <p className="mt-1 flex-1 text-sm leading-6 text-muted-foreground">{t(cap.description)}</p>
                  <button
                    type="button"
                    onClick={() => go(cap)}
                    aria-label={`${t("Open")} ${t(cap.title)}`}
                    className="mt-4 inline-flex items-center gap-1 self-start rounded text-sm font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
                  >
                    {t("Open")}
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden />
                  </button>
                </Card>
              </li>
            );
          })}
        </ul>
      </section>

      <section aria-labelledby="overview-how">
        <h2 id="overview-how" className="mb-3 text-sm font-semibold text-foreground">
          {t("How it works")}
        </h2>
        <ol className="grid gap-px overflow-hidden rounded-lg border border-border bg-border sm:grid-cols-3">
          {config.steps.map((step, i) => (
            <li key={step.title} className="bg-card p-5">
              <span className="grid h-6 w-6 place-items-center rounded-full border border-border text-xs font-semibold text-muted-foreground">
                {i + 1}
              </span>
              <p className="mt-3 font-medium text-foreground">{t(step.title)}</p>
              <p className="mt-1 text-sm leading-6 text-muted-foreground">{t(step.description)}</p>
            </li>
          ))}
        </ol>
      </section>

      {config.pipelines && config.pipelines.length > 0 && (
        <section aria-labelledby="overview-pipelines">
          <h2 id="overview-pipelines" className="mb-3 text-sm font-semibold text-foreground">
            {t("Example pipelines")}
          </h2>
          <ul className="grid gap-4 sm:grid-cols-2">
            {config.pipelines.map((p) => (
              <li key={p.title} className="rounded-lg border border-border bg-card p-5">
                <p className="font-medium text-foreground">{t(p.title)}</p>
                <ol className="mt-3 flex flex-wrap items-center gap-1.5" aria-label={t(p.title)}>
                  {p.steps.map((s, i) => (
                    <li key={`${s}-${i}`} className="flex items-center gap-1.5">
                      {i > 0 && <ArrowRight className="h-3.5 w-3.5 text-muted-foreground" aria-hidden />}
                      <code className="rounded border border-border bg-muted px-2 py-0.5 font-mono text-xs text-foreground">
                        {s}
                      </code>
                    </li>
                  ))}
                </ol>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="grid gap-4 lg:grid-cols-5">
        <Card
          className="lg:col-span-3"
          title="API"
          subtitle={config.api.description}
          actions={<Badge tone="neutral">{prefix}</Badge>}
        >
          <div className="relative">
            <pre className="overflow-x-auto rounded-md border border-border bg-muted p-4 pr-12 font-mono text-xs leading-5 text-foreground">
              <code>{curl}</code>
            </pre>
            <button
              type="button"
              onClick={copy}
              aria-label={copied ? t("Copied") : t("Copy curl example")}
              title={copied ? t("Copied") : t("Copy curl example")}
              className="absolute right-2 top-2 grid h-8 w-8 place-items-center rounded-md border border-border bg-card text-muted-foreground transition hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
            >
              {copied ? <Check className="h-4 w-4 text-accent" aria-hidden /> : <Copy className="h-4 w-4" aria-hidden />}
            </button>
          </div>
          <p className="mt-3 text-xs text-muted-foreground">
            {t("Every call is authenticated with an X-API-Key header.")}{" "}
            <button
              type="button"
              onClick={() => onNavigate("api-keys")}
              className="font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/40"
            >
              {t("Create an API key")}
            </button>
          </p>
        </Card>

        <Card className="lg:col-span-2" title="Why on-prem" icon={<ShieldCheck className="h-4 w-4" aria-hidden />}>
          <ul className="space-y-4">
            {ON_PREM_POINTS.map((p) => {
              const PIcon = p.icon;
              return (
                <li key={p.title} className="flex gap-3">
                  <PIcon className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
                  <div>
                    <p className="text-sm font-medium text-foreground">{t(p.title)}</p>
                    <p className="mt-0.5 text-sm leading-6 text-muted-foreground">{t(p.description)}</p>
                  </div>
                </li>
              );
            })}
          </ul>
        </Card>
      </div>
    </div>
  );
}
