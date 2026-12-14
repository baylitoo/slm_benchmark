"use client";

import { Card } from "../../ui";
import { Table, type Column } from "../../patterns/Table";
import { useI18n } from "@/lib/i18n";
import type { EInvoice, EInvoiceLine, EInvoiceParty, EInvoiceVat } from "@/lib/api/documents_einvoice";

function amount(value: string | null | undefined, currency?: string | null): string {
  if (value == null || value === "") return "-";
  const n = Number(value);
  const text = Number.isFinite(n)
    ? n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    : value;
  return currency ? `${text} ${currency}` : text;
}

function PartyBlock({ title, party }: { title: string; party: EInvoiceParty }) {
  const { t } = useI18n();
  const a = party.address ?? {};
  const place = [a.postcode, a.city, a.country_code].filter(Boolean).join(" ");
  return (
    <div className="min-w-0">
      <p className="text-xs font-medium text-muted-foreground">{t(title)}</p>
      <p className="mt-1 truncate text-sm font-medium text-foreground">{party.name || "-"}</p>
      {a.line1 && <p className="truncate text-xs text-muted-foreground">{a.line1}</p>}
      {place && <p className="truncate text-xs text-muted-foreground">{place}</p>}
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
        <dt className="text-muted-foreground">SIREN</dt>
        <dd className="font-mono text-foreground">{party.siren || "-"}</dd>
        <dt className="text-muted-foreground">SIRET</dt>
        <dd className="font-mono text-foreground">{party.siret || "-"}</dd>
        <dt className="text-muted-foreground">{t("VAT id")}</dt>
        <dd className="font-mono text-foreground">{party.vat_id || "-"}</dd>
      </dl>
    </div>
  );
}

export function InvoiceSummary({ invoice }: { invoice: EInvoice }) {
  const { t } = useI18n();
  const tot = invoice.totals ?? {};
  const cur = invoice.currency;
  const rows: [string, string | null | undefined][] = [
    ["Lines total", tot.line_total],
    ["Total excl. VAT", tot.tax_basis_total],
    ["VAT", tot.tax_total],
    ["Total incl. VAT", tot.grand_total],
    ["Amount due", tot.due_payable],
  ];
  return (
    <Card
      title={`${t(invoice.type_code === "381" ? "Credit note" : "Invoice")} ${invoice.number ?? ""}`}
      subtitle={[
        invoice.issue_date ? `${t("Issued")} ${invoice.issue_date}` : null,
        invoice.payment?.due_date ? `${t("Due")} ${invoice.payment.due_date}` : null,
      ]
        .filter(Boolean)
        .join(" · ")}
    >
      <div className="grid gap-6 md:grid-cols-3">
        <PartyBlock title="Seller" party={invoice.seller} />
        <PartyBlock title="Buyer" party={invoice.buyer} />
        <dl className="grid grid-cols-[1fr_auto] gap-y-1 text-sm">
          {rows.map(([label, value]) => (
            <div key={label} className="contents">
              <dt className="text-muted-foreground">{t(label)}</dt>
              <dd
                className={
                  label === "Amount due"
                    ? "text-right font-semibold tabular-nums text-foreground"
                    : "text-right tabular-nums text-foreground"
                }
              >
                {amount(value, cur)}
              </dd>
            </div>
          ))}
        </dl>
      </div>
      {(invoice.payment?.iban || invoice.payment?.terms) && (
        <p className="mt-4 border-t border-border pt-3 text-xs text-muted-foreground">
          {invoice.payment.iban && (
            <span className="mr-4">
              IBAN <span className="font-mono text-foreground">{invoice.payment.iban}</span>
            </span>
          )}
          {invoice.payment.terms}
        </p>
      )}
    </Card>
  );
}

export function LinesTable({ invoice }: { invoice: EInvoice }) {
  const columns: Column<EInvoiceLine>[] = [
    { key: "id", header: "#", render: (l) => l.line_id ?? "", className: "w-10" },
    { key: "name", header: "Item", render: (l) => l.name ?? "-" },
    {
      key: "qty",
      header: "Quantity",
      render: (l) => `${l.quantity ?? "-"} ${l.unit_code ?? ""}`,
      className: "text-right",
    },
    { key: "price", header: "Net price", render: (l) => amount(l.net_price), className: "text-right" },
    {
      key: "vat",
      header: "VAT",
      render: (l) => `${l.vat_category ?? ""} ${l.vat_rate != null ? `${Number(l.vat_rate)}%` : ""}`,
    },
    {
      key: "net",
      header: "Net amount",
      render: (l) => amount(l.net_amount, invoice.currency),
      className: "text-right tabular-nums",
      sortAccessor: (l) => Number(l.net_amount ?? 0),
    },
  ];
  return (
    <Table
      columns={columns}
      rows={invoice.lines}
      getRowKey={(l, i) => `${l.line_id ?? ""}-${i}`}
      emptyLabel="No invoice lines"
      emptyDescription="MINIMUM and BASIC WL profiles carry totals only."
    />
  );
}

export function VatTable({ invoice }: { invoice: EInvoice }) {
  const columns: Column<EInvoiceVat>[] = [
    { key: "cat", header: "Category", render: (v) => v.category ?? "-" },
    { key: "rate", header: "Rate", render: (v) => (v.rate != null ? `${Number(v.rate)}%` : "-") },
    {
      key: "basis",
      header: "Taxable amount",
      render: (v) => amount(v.basis_amount, invoice.currency),
      className: "text-right tabular-nums",
    },
    {
      key: "tax",
      header: "VAT amount",
      render: (v) => amount(v.tax_amount, invoice.currency),
      className: "text-right tabular-nums",
    },
  ];
  return (
    <Table
      columns={columns}
      rows={invoice.vat_breakdown}
      getRowKey={(v, i) => `${v.category}-${v.rate}-${i}`}
      emptyLabel="No VAT breakdown"
    />
  );
}
