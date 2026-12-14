"use client";

import { useEffect, useState } from "react";
import { RotateCcw, Save } from "lucide-react";
import { Alert, Badge, Button, Card, Field, Select, TextInput } from "@/components/ui";
import { useI18n } from "@/lib/i18n";
import {
  SAVINGS_SURFACES,
  type FrontierPrice,
  type PriceBook,
  type PriceBookView,
} from "@/lib/api/inference_savings";

function num(value: string): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
}

function hostOf(source: string): string | null {
  try {
    return new URL(source).hostname || null;
  } catch {
    return null;
  }
}

/** Edit the tenant's price book: FX, self-hosted cost, reference prices, surface mapping. */
export function PriceEditor({
  view,
  onSave,
  onReset,
}: {
  view: PriceBookView;
  onSave: (book: PriceBook) => Promise<void>;
  onReset: () => Promise<void>;
}) {
  const { t } = useI18n();
  const [book, setBook] = useState<PriceBook>(view.book);
  const [busy, setBusy] = useState<"save" | "reset" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => setBook(view.book), [view.book]);

  const dirty = JSON.stringify(book) !== JSON.stringify(view.book);

  function setPrice(index: number, patch: Partial<FrontierPrice>) {
    setBook((b) => ({
      ...b,
      prices: b.prices.map((p, i) => (i === index ? { ...p, ...patch } : p)),
    }));
  }

  async function run(kind: "save" | "reset") {
    setBusy(kind);
    setError(null);
    try {
      if (kind === "save") await onSave(book);
      else await onReset();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <Card
      title="Price book"
      subtitle="Reference list prices: edit them to match your contract."
      actions={
        <div className="flex items-center gap-2">
          <Badge tone={view.persisted ? "info" : "neutral"}>
            {view.persisted ? "Custom" : "Reference"}
          </Badge>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void run("reset")}
            loading={busy === "reset"}
            disabled={!view.persisted || busy !== null}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset to reference
          </Button>
          <Button
            size="sm"
            onClick={() => void run("save")}
            loading={busy === "save"}
            disabled={!dirty || busy !== null}
          >
            <Save className="h-3.5 w-3.5" />
            Save prices
          </Button>
        </div>
      }
      bodyClassName="space-y-5"
    >
      {error && <Alert tone="err">{error}</Alert>}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Currency" htmlFor="savings-currency">
          <TextInput
            id="savings-currency"
            value={book.currency}
            maxLength={3}
            onChange={(e) => setBook({ ...book, currency: e.target.value.toUpperCase() })}
          />
        </Field>
        <Field label="USD per currency unit" htmlFor="savings-fx" hint={book.fx_source || undefined}>
          <TextInput
            id="savings-fx"
            type="number"
            step="0.0001"
            min={0}
            value={book.usd_per_unit}
            onChange={(e) => setBook({ ...book, usd_per_unit: num(e.target.value) || 1 })}
          />
        </Field>
        <Field label="Server cost per month" htmlFor="savings-server">
          <TextInput
            id="savings-server"
            type="number"
            step="1"
            min={0}
            value={book.self_hosted.server_month}
            onChange={(e) =>
              setBook({
                ...book,
                self_hosted: { ...book.self_hosted, server_month: num(e.target.value) },
              })
            }
          />
        </Field>
        <Field label="Serving nodes" htmlFor="savings-nodes">
          <TextInput
            id="savings-nodes"
            type="number"
            step="1"
            min={1}
            value={book.self_hosted.nodes}
            onChange={(e) =>
              setBook({
                ...book,
                self_hosted: {
                  ...book.self_hosted,
                  nodes: Math.max(1, Math.round(num(e.target.value))),
                },
              })
            }
          />
        </Field>
      </div>

      <div>
        <p className="mb-2 text-xs font-medium text-foreground">{t("Compare each surface with")}</p>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {SAVINGS_SURFACES.map((surface) => (
            <Field key={surface} label={surface} htmlFor={`savings-map-${surface}`}>
              <Select
                id={`savings-map-${surface}`}
                value={book.surface_map[surface] ?? ""}
                onChange={(e) =>
                  setBook({
                    ...book,
                    surface_map: { ...book.surface_map, [surface]: e.target.value || null },
                  })
                }
              >
                <option value="">Not priced</option>
                {book.prices.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </Select>
            </Field>
          ))}
        </div>
      </div>

      <div className="scroll-thin overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-border bg-muted/40 text-xs text-muted-foreground">
            <tr>
              <th className="px-4 py-2.5 font-medium">{t("Reference model")}</th>
              <th className="px-4 py-2.5 font-medium">{t("Input (USD)")}</th>
              <th className="px-4 py-2.5 font-medium">{t("Output (USD)")}</th>
              <th className="px-4 py-2.5 font-medium">{t("Source")}</th>
            </tr>
          </thead>
          <tbody>
            {book.prices.map((p, i) => {
              const perRequest = p.unit === "requests";
              const host = p.source ? hostOf(p.source) : null;
              return (
                <tr key={p.id} className="border-t border-border/60 first:border-t-0">
                  <td className="px-4 py-2">
                    <div className="font-medium text-foreground">{p.label}</div>
                    <div className="text-xs text-muted-foreground">{p.provider}</div>
                  </td>
                  <td className="px-4 py-2">
                    <TextInput
                      aria-label={`${p.label} input price`}
                      type="number"
                      step="0.01"
                      min={0}
                      className="h-8 w-28"
                      value={p.input_usd}
                      onChange={(e) => setPrice(i, { input_usd: num(e.target.value) })}
                    />
                    <div className="mt-1 text-xs text-muted-foreground">
                      {t(perRequest ? "per 1k requests" : "per 1M tokens")}
                    </div>
                  </td>
                  <td className="px-4 py-2">
                    {perRequest ? (
                      <span className="text-xs text-muted-foreground">{t("Not used for per-request prices")}</span>
                    ) : (
                      <>
                        <TextInput
                          aria-label={`${p.label} output price`}
                          type="number"
                          step="0.01"
                          min={0}
                          className="h-8 w-28"
                          value={p.output_usd}
                          onChange={(e) => setPrice(i, { output_usd: num(e.target.value) })}
                        />
                        <div className="mt-1 text-xs text-muted-foreground">{t("per 1M tokens")}</div>
                      </>
                    )}
                  </td>
                  <td className="px-4 py-2 text-xs text-muted-foreground">
                    {host ? (
                      <a
                        href={p.source}
                        target="_blank"
                        rel="noreferrer"
                        className="underline decoration-border underline-offset-2 hover:text-foreground"
                      >
                        {host}
                      </a>
                    ) : (
                      p.source || "—"
                    )}
                    {p.as_of && <span className="ml-1.5">· {p.as_of}</span>}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
