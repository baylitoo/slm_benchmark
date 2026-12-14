"use client";

import { useId, useMemo, useState } from "react";
import { cn } from "@/lib/cn";
import {
  computeRoi,
  DEFAULT_INPUTS,
  REFERENCE_PRICES,
  REFERENCE_PRICES_LABEL,
  referencePriceEur,
  type RoiInputs,
} from "./roi";

type FieldSpec = { key: keyof RoiInputs; label: string; hint?: string; step?: number };

const GROUPS: { title: string; note?: string; reference?: boolean; fields: FieldSpec[] }[] = [
  {
    title: "Your volume",
    fields: [
      { key: "documentsPerMonth", label: "Documents per month", step: 1000 },
      { key: "pagesPerDocument", label: "Pages per document", step: 1 },
      { key: "tokensPerPage", label: "Average input tokens per page", hint: "Text plus prompt; scans sent as images often cost more.", step: 100 },
      { key: "outputTokensPerDocument", label: "Output tokens per document", hint: "Size of the extracted JSON or answer.", step: 50 },
    ],
  },
  {
    title: "Frontier API price (EUR per 1M tokens)",
    note: REFERENCE_PRICES_LABEL,
    reference: true,
    fields: [
      { key: "inputPricePerMillion", label: "Input tokens", step: 0.1 },
      { key: "outputPricePerMillion", label: "Output tokens", step: 0.1 },
    ],
  },
  {
    title: "Self-hosted",
    fields: [
      { key: "serverCostPerMonth", label: "Cost per server (EUR / month)", hint: "Rental or amortised hardware, power and hosting.", step: 10 },
      { key: "servers", label: "Number of servers", step: 1 },
    ],
  },
];

const eur = new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR", maximumFractionDigits: 0 });
const eurPrecise = new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR", maximumFractionDigits: 4 });
const num = new Intl.NumberFormat("en-IE", { maximumFractionDigits: 0 });

function NumberField({ spec, value, onChange }: { spec: FieldSpec; value: string; onChange: (v: string) => void }) {
  const id = useId();
  const hintId = `${id}-hint`;
  return (
    <div>
      <label htmlFor={id} className="text-sm font-medium text-foreground">
        {spec.label}
      </label>
      <input
        id={id}
        type="number"
        inputMode="decimal"
        min={0}
        step={spec.step}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-describedby={spec.hint ? hintId : undefined}
        className="mt-1.5 h-10 w-full rounded-lg border border-input bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
      {spec.hint && (
        <p id={hintId} className="mt-1 text-xs text-muted-foreground">
          {spec.hint}
        </p>
      )}
    </div>
  );
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: "good" | "bad" }) {
  return (
    <div className="rounded-lg border border-border bg-background px-4 py-3">
      <dt className="text-xs font-medium text-muted-foreground">{label}</dt>
      <dd
        className={cn(
          "mt-1 text-xl font-semibold tabular-nums text-foreground",
          tone === "good" && "text-accent",
          tone === "bad" && "text-muted-foreground",
        )}
      >
        {value}
      </dd>
    </div>
  );
}

export function RoiCalculator() {
  const [values, setValues] = useState<Record<keyof RoiInputs, string>>(
    () => Object.fromEntries(Object.entries(DEFAULT_INPUTS).map(([k, v]) => [k, String(v)])) as Record<keyof RoiInputs, string>,
  );

  const [reference, setReference] = useState<string>(REFERENCE_PRICES.defaultId);
  const referenceId = useId();

  function pickReference(id: string) {
    setReference(id);
    const price = referencePriceEur(id);
    if (!price) return;
    setValues((prev) => ({
      ...prev,
      inputPricePerMillion: String(price.input),
      outputPricePerMillion: String(price.output),
    }));
  }

  const result = useMemo(() => {
    const parsed = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, v === "" ? 0 : Number(v)]));
    return computeRoi(parsed as unknown as RoiInputs);
  }, [values]);

  const saves = result.monthlySavings > 0;

  return (
    <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
      <form className="space-y-6 rounded-xl border border-border bg-card p-5 shadow-card sm:p-6" onSubmit={(e) => e.preventDefault()}>
        {GROUPS.map((group) => (
          <fieldset key={group.title}>
            <legend className="text-sm font-semibold text-foreground">{group.title}</legend>
            {group.note && <p className="mt-1 text-xs text-muted-foreground">{group.note}</p>}
            {group.reference && (
              <div className="mt-3">
                <label htmlFor={referenceId} className="text-sm font-medium text-foreground">
                  Reference model
                </label>
                <select
                  id={referenceId}
                  value={reference}
                  onChange={(e) => pickReference(e.target.value)}
                  className="mt-1.5 h-10 w-full rounded-lg border border-input bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  {REFERENCE_PRICES.models.filter((m) => m.outputUsd > 0).map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.provider} {m.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="mt-3 grid gap-4 sm:grid-cols-2">
              {group.fields.map((spec) => (
                <NumberField
                  key={spec.key}
                  spec={spec}
                  value={values[spec.key]}
                  onChange={(v) => setValues((prev) => ({ ...prev, [spec.key]: v }))}
                />
              ))}
            </div>
          </fieldset>
        ))}
        <button
          type="button"
          onClick={() => {
            setReference(REFERENCE_PRICES.defaultId);
            setValues(Object.fromEntries(Object.entries(DEFAULT_INPUTS).map(([k, v]) => [k, String(v)])) as Record<keyof RoiInputs, string>);
          }}
          className="text-sm font-medium text-accent hover:underline"
        >
          Reset to defaults
        </button>
      </form>

      <section aria-labelledby="roi-results" className="h-fit rounded-xl border border-accent/40 bg-accent/5 p-5 shadow-glow sm:p-6 lg:sticky lg:top-24">
        <h2 id="roi-results" className="text-sm font-semibold text-foreground">
          Monthly estimate
        </h2>
        <dl className="mt-4 grid gap-3 sm:grid-cols-2" aria-live="polite">
          <Stat label="Frontier API cost" value={eur.format(result.frontierMonthly)} />
          <Stat label="Self-hosted cost" value={eur.format(result.selfHostedMonthly)} />
          <Stat
            label={saves ? "Monthly savings" : "Monthly extra cost"}
            value={eur.format(Math.abs(result.monthlySavings))}
            tone={saves ? "good" : "bad"}
          />
          <Stat label={saves ? "Annual savings" : "Annual extra cost"} value={eur.format(Math.abs(result.annualSavings))} tone={saves ? "good" : "bad"} />
        </dl>
        <dl className="mt-5 space-y-2 border-t border-border pt-4 text-sm">
          <div className="flex justify-between gap-4">
            <dt className="text-muted-foreground">Break-even volume</dt>
            <dd className="font-medium tabular-nums text-foreground">
              {result.breakEvenDocuments === null ? "n/a" : `${num.format(result.breakEvenDocuments)} documents / month`}
            </dd>
          </div>
          <div className="flex justify-between gap-4">
            <dt className="text-muted-foreground">API cost per document</dt>
            <dd className="font-medium tabular-nums text-foreground">{eurPrecise.format(result.frontierCostPerDocument)}</dd>
          </div>
          <div className="flex justify-between gap-4">
            <dt className="text-muted-foreground">Tokens per month (in / out)</dt>
            <dd className="font-medium tabular-nums text-foreground">
              {num.format(result.inputTokensPerMonth)} / {num.format(result.outputTokensPerMonth)}
            </dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
