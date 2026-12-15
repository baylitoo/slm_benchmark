"use client";

import { useCallback, useEffect, useState } from "react";
import { Download, PiggyBank } from "lucide-react";
import { Alert, Badge, Button, Card, Segmented } from "@/components/ui";
import { PageHeader } from "@/components/patterns/PageHeader";
import { StatRow, StatTile } from "@/components/patterns/StatTile";
import { Table, type Column } from "@/components/patterns/Table";
import { useI18n } from "@/lib/i18n";
import {
  getPricing,
  getSavings,
  getSavingsCsv,
  resetPricing,
  savePricing,
  type PriceBook,
  type PriceBookView,
  type SavingsGroup,
  type SavingsGroupBy,
  type SavingsReport,
  type SavingsWindow,
} from "@/lib/api/inference_savings";
import { SavingsChart } from "./savings/SavingsChart";
import { PriceEditor } from "./savings/PriceEditor";
import { downloadText, formatCount, formatMoney } from "./savings/format";

const WINDOWS: { value: SavingsWindow; label: string }[] = [
  { value: "24h", label: "24 hours" },
  { value: "7d", label: "7 days" },
  { value: "30d", label: "30 days" },
];

const GROUPS: { value: SavingsGroupBy; label: string }[] = [
  { value: "model", label: "Model" },
  { value: "key", label: "API key" },
  { value: "day", label: "Day" },
  { value: "surface", label: "Surface" },
];

export function Savings({ active }: { active: boolean }) {
  const { t, locale } = useI18n();
  const [range, setRange] = useState<SavingsWindow>("30d");
  const [groupBy, setGroupBy] = useState<SavingsGroupBy>("model");
  const [report, setReport] = useState<SavingsReport | null>(null);
  const [pricing, setPricing] = useState<PriceBookView | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    setLoading(true);
    getSavings(range, groupBy)
      .then((r) => {
        if (cancelled) return;
        setReport(r);
        setError(null);
      })
      .catch((e) => !cancelled && setError(e))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [active, range, groupBy, version]);

  // Loaded once: refetching on filter or tab changes would reset unsaved price edits.
  const hasPricing = pricing !== null;
  useEffect(() => {
    if (!active || hasPricing) return;
    let cancelled = false;
    getPricing()
      .then((p) => !cancelled && setPricing(p))
      .catch((e) => !cancelled && setError(e));
    return () => {
      cancelled = true;
    };
  }, [active, hasPricing]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);

  async function save(book: PriceBook) {
    setPricing(await savePricing(book));
    reload();
  }

  async function reset() {
    setPricing(await resetPricing());
    reload();
  }

  async function exportCsv() {
    setExporting(true);
    try {
      const csv = await getSavingsCsv(range, groupBy);
      downloadText(csv, `savings-${range}-by-${groupBy}.csv`);
    } catch (e) {
      setError(e);
    } finally {
      setExporting(false);
    }
  }

  const currency = report?.currency ?? pricing?.book.currency ?? "EUR";
  const money = (v: number) => formatMoney(v, currency, locale);
  const totals = report?.totals;

  const columns: Column<SavingsGroup>[] = [
    {
      key: "label",
      header: GROUPS.find((g) => g.value === groupBy)?.label ?? "Group",
      render: (g) => (
        <div>
          <div className="font-medium text-foreground">{t(g.label)}</div>
          {g.references.length > 0 && (
            <div className="text-xs text-muted-foreground">
              {t("vs")} {g.references.join(", ")}
            </div>
          )}
        </div>
      ),
      sortAccessor: (g) => g.label,
    },
    {
      key: "requests",
      header: "Requests",
      className: "text-right tabular-nums",
      render: (g) => (
        <span className="inline-flex items-center gap-1.5">
          {formatCount(g.requests, locale)}
          {g.estimated_requests > 0 && (
            <Badge tone="warn">{`~${formatCount(g.estimated_requests, locale)}`}</Badge>
          )}
          {g.unpriced_requests > 0 && (
            <Badge>{`${formatCount(g.unpriced_requests, locale)} ${t("unpriced")}`}</Badge>
          )}
        </span>
      ),
      sortAccessor: (g) => g.requests,
    },
    {
      key: "tokens",
      header: "Tokens (in / out)",
      className: "text-right tabular-nums",
      render: (g) =>
        `${formatCount(g.prompt_tokens, locale)} / ${formatCount(g.completion_tokens, locale)}`,
      sortAccessor: (g) => g.prompt_tokens + g.completion_tokens,
    },
    {
      key: "frontier",
      header: "Frontier API cost",
      className: "text-right tabular-nums",
      render: (g) => money(g.frontier_cost),
      sortAccessor: (g) => g.frontier_cost,
    },
    {
      key: "self_hosted",
      header: "Self-hosted cost",
      className: "text-right tabular-nums",
      render: (g) => money(g.self_hosted_cost),
      sortAccessor: (g) => g.self_hosted_cost,
    },
    {
      key: "savings",
      header: "Savings",
      className: "text-right tabular-nums font-medium",
      render: (g) => (
        <span className={g.savings < 0 ? "text-rose-600 dark:text-rose-400" : "text-foreground"}>
          {money(g.savings)}
        </span>
      ),
      sortAccessor: (g) => g.savings,
    },
  ];

  return (
    <div>
      <PageHeader
        title="Savings"
        subtitle="What your self-hosted traffic would have cost on frontier APIs."
        actions={
          <Button
            variant="secondary"
            onClick={() => void exportCsv()}
            loading={exporting}
            disabled={!report || report.groups.length === 0}
          >
            <Download className="h-4 w-4" />
            Export CSV
          </Button>
        }
      />

      <div className="mb-4 flex flex-wrap items-center gap-2">
        <Segmented value={range} onChange={setRange} options={WINDOWS} />
        <Segmented value={groupBy} onChange={setGroupBy} options={GROUPS} />
      </div>

      {report && !report.self_hosted_configured && (
        <Alert tone="info" className="mb-4">
          {t("Set your server cost per month in the price book below to see net savings.")}
        </Alert>
      )}
      {report && error != null && (
        <Alert tone="err" className="mb-4">
          {error instanceof Error ? error.message : String(error)}
        </Alert>
      )}

      <StatRow className="mb-4 lg:grid-cols-4">
        <StatTile
          label="Frontier API cost"
          value={totals ? money(totals.frontier_cost) : "—"}
          detail={totals ? `${formatCount(totals.priced_requests, locale)} ${t("priced requests")}` : undefined}
        />
        <StatTile
          label="Self-hosted cost"
          value={totals ? money(totals.self_hosted_cost) : "—"}
          detail={
            pricing
              ? `${pricing.book.self_hosted.nodes} × ${money(pricing.book.self_hosted.server_month)} ${t("per server-month")}`
              : undefined
          }
        />
        <StatTile
          label="Net savings"
          value={totals ? money(totals.savings) : "—"}
          detail={WINDOWS.find((w) => w.value === range)?.label}
        />
        <StatTile
          label="Projected per month"
          value={totals ? money(totals.monthly_savings) : "—"}
          detail={totals ? `${money(totals.annual_savings)} ${t("per year")}` : undefined}
        />
      </StatRow>

      {report && report.groups.length > 0 && (
        <Card className="mb-4">
          <SavingsChart
            groups={groupBy === "day" ? report.groups.slice(-14) : report.groups.slice(0, 12)}
            currency={currency}
          />
        </Card>
      )}

      <div className="mb-4">
        <Table
          columns={columns}
          rows={report?.groups ?? null}
          getRowKey={(g) => g.key}
          loading={loading}
          error={report ? null : error}
          emptyLabel="No usage in this window"
          emptyDescription="Savings appear once requests are served through the gateway."
          emptyIcon={<PiggyBank className="h-5 w-5" />}
        />
      </div>

      {pricing && <PriceEditor view={pricing} onSave={save} onReset={reset} />}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">
        {t(
          "Estimates only. Frontier prices are public list prices at the date shown, converted with the rate in the price book; requests without recorded token counts are priced at the same model's average (marked ~). Edit the price book to match your contract.",
        )}
      </p>
    </div>
  );
}
