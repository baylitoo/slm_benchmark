"use client";

import { useEffect, useMemo, useState } from "react";
import { ScanSearch } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { readSampleText, SamplePicker, type BuiltInSample } from "../patterns/SamplePicker";
import { Table, type Column } from "../patterns/Table";
import { Toolbar } from "../patterns/Toolbar";
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  Field,
  Select,
  TextArea,
  TextInput,
} from "../ui";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import {
  detectPii,
  getPiiEntities,
  getPiiModels,
  type PiiAnalyzer,
  type PiiAnalyzerInfo,
  type PiiDetectResponse,
  type PiiGuardModel,
  type PiiSpan,
} from "@/lib/api/security_pii";

export const PII_SAMPLE = `Facture n° 2026-0412 — ACME Conseil SAS, SIRET 732 829 320 00074, TVA FR44 732829320.
Contact : Marie Dupont, marie.dupont@acme-conseil.fr, tél. 06 12 34 56 78.
Règlement par virement sur l'IBAN FR76 3000 6000 0112 3456 7890 189.

Hi John, please charge the deposit to card 4111 1111 1111 1111 and call me at +1 (415) 555-0132.
My SSN is 123-45-6789; the VPN gateway is 10.20.30.40.`;

const PALETTE = [
  "bg-sky-500/15 text-sky-800 ring-sky-500/40 dark:text-sky-200",
  "bg-violet-500/15 text-violet-800 ring-violet-500/40 dark:text-violet-200",
  "bg-amber-500/20 text-amber-900 ring-amber-500/40 dark:text-amber-200",
  "bg-emerald-500/15 text-emerald-800 ring-emerald-500/40 dark:text-emerald-200",
  "bg-rose-500/15 text-rose-800 ring-rose-500/40 dark:text-rose-200",
  "bg-teal-500/15 text-teal-800 ring-teal-500/40 dark:text-teal-200",
  "bg-orange-500/15 text-orange-800 ring-orange-500/40 dark:text-orange-200",
  "bg-fuchsia-500/15 text-fuchsia-800 ring-fuchsia-500/40 dark:text-fuchsia-200",
  "bg-lime-500/20 text-lime-900 ring-lime-500/40 dark:text-lime-200",
  "bg-indigo-500/15 text-indigo-800 ring-indigo-500/40 dark:text-indigo-200",
];

const isTextSample = (sample: { kind: string }) => sample.kind === "text";
const BUILT_IN_SAMPLES: BuiltInSample[] = [
  { id: "invoice-excerpt", title: "Invoice excerpt with contact details", text: PII_SAMPLE },
];

function colorFor(type: string, order: string[]): string {
  const index = order.indexOf(type);
  const slot = index >= 0 ? index : [...type].reduce((a, c) => a + c.charCodeAt(0), 0);
  return PALETTE[slot % PALETTE.length];
}

/** Split text into plain and highlighted segments (span offsets are code points). */
export function segmentText(text: string, spans: PiiSpan[]): { text: string; span?: PiiSpan }[] {
  const chars = Array.from(text);
  const out: { text: string; span?: PiiSpan }[] = [];
  let cursor = 0;
  for (const span of [...spans].sort((a, b) => a.start - b.start)) {
    if (span.start < cursor) continue;
    if (span.start > cursor) out.push({ text: chars.slice(cursor, span.start).join("") });
    out.push({ text: chars.slice(span.start, span.end).join(""), span });
    cursor = span.end;
  }
  if (cursor < chars.length) out.push({ text: chars.slice(cursor).join("") });
  return out;
}

export function Pii({ active }: { active: boolean }) {
  const { t } = useI18n();
  const [text, setText] = useState("");
  const [analyzers, setAnalyzers] = useState<PiiAnalyzer[]>(["regex"]);
  const [catalog, setCatalog] = useState<PiiAnalyzerInfo[]>([]);
  const [models, setModels] = useState<PiiGuardModel[]>([]);
  const [modelsReason, setModelsReason] = useState<string | null>(null);
  const [model, setModel] = useState("");
  const [minScore, setMinScore] = useState("0.5");
  const [selected, setSelected] = useState<string[]>([]);
  const [result, setResult] = useState<PiiDetectResponse | null>(null);
  const [analyzed, setAnalyzed] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!active || loaded) return;
    setLoaded(true);
    getPiiEntities()
      .then((r) => setCatalog(r.analyzers))
      .catch(() => setCatalog([]));
    getPiiModels()
      .then((r) => {
        setModels(r.models);
        setModelsReason(r.reason);
        if (r.models.length > 0) setModel((m) => m || r.models[0].name);
      })
      .catch((e: unknown) => setModelsReason(e instanceof Error ? e.message : String(e)));
  }, [active, loaded]);

  const typeOrder = useMemo(() => {
    const seen: string[] = [];
    for (const a of catalog) for (const ty of a.types) if (!seen.includes(ty.type)) seen.push(ty.type);
    return seen;
  }, [catalog]);

  const available = useMemo(() => {
    const seen = new Map<string, string>();
    for (const a of catalog) {
      if (!analyzers.includes(a.id)) continue;
      for (const ty of a.types) if (!seen.has(ty.type)) seen.set(ty.type, ty.description);
    }
    return [...seen.entries()].map(([type, description]) => ({ type, description }));
  }, [catalog, analyzers]);

  const modelUnavailable = models.length === 0;
  const useModel = analyzers.includes("model");

  function toggleAnalyzer(id: PiiAnalyzer, on: boolean) {
    setAnalyzers((cur) => (on ? [...cur.filter((a) => a !== id), id] : cur.filter((a) => a !== id)));
  }

  function toggleType(type: string) {
    setSelected((cur) => (cur.includes(type) ? cur.filter((x) => x !== type) : [...cur, type]));
  }

  const filter = selected.filter((s) => available.some((a) => a.type === s));

  async function run() {
    setRunning(true);
    setError(null);
    try {
      const score = Number(minScore);
      const response = await detectPii({
        text,
        analyzers,
        entity_types: filter.length > 0 ? filter : undefined,
        model: useModel ? model : undefined,
        min_score: Number.isFinite(score) ? Math.min(Math.max(score, 0), 1) : 0,
      });
      setResult(response);
      setAnalyzed(text);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  const spans = result?.results[0]?.spans ?? [];
  const canRun = text.trim().length > 0 && analyzers.length > 0 && (!useModel || !!model);

  const columns: Column<PiiSpan>[] = [
    {
      key: "type",
      header: "Type",
      sortAccessor: (s) => s.type,
      render: (s) => (
        <span className={cn("rounded px-1.5 py-0.5 text-xs font-medium ring-1", colorFor(s.type, typeOrder))}>
          {s.type}
        </span>
      ),
    },
    { key: "text", header: "Text", render: (s) => <span className="font-mono text-xs">{s.text}</span> },
    {
      key: "offsets",
      header: "Offsets",
      sortAccessor: (s) => s.start,
      render: (s) => (
        <span className="tabular-nums text-muted-foreground">
          {s.start}–{s.end}
        </span>
      ),
    },
    {
      key: "score",
      header: "Score",
      sortAccessor: (s) => s.score,
      render: (s) => <span className="tabular-nums">{s.score.toFixed(2)}</span>,
    },
    {
      key: "analyzer",
      header: "Analyzer",
      sortAccessor: (s) => s.analyzer,
      render: (s) => (
        <Badge tone={s.analyzer === "model" ? "info" : "neutral"}>
          {s.analyzer === "model" ? "Model" : "Rules"}
        </Badge>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="PII detection"
        subtitle="Find personal data in text with checksum-validated rules and an optional encoder model."
        actions={
          <Button onClick={run} loading={running} disabled={!canRun}>
            {!running && <ScanSearch className="h-4 w-4" />}
            Detect
          </Button>
        }
      />

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <Card
          title="Text"
          actions={
            <SamplePicker
              use="pii"
              filter={isTextSample}
              builtIn={BUILT_IN_SAMPLES}
              onSelect={async (file) => setText(await readSampleText(file))}
            />
          }
        >
          <TextArea
            aria-label="Text to analyze"
            rows={9}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste an email, invoice or support ticket…"
          />
        </Card>

        <Card title="Analyzers" bodyClassName="space-y-4">
          <Checkbox
            label="Pattern rules"
            hint="Emails, phones, IBAN, cards, national and French business IDs."
            checked={analyzers.includes("regex")}
            onChange={(e) => toggleAnalyzer("regex", e.target.checked)}
          />
          <Checkbox
            label="Encoder model"
            hint="Names, organizations, addresses and more, from a deployed encoder."
            checked={useModel}
            disabled={modelUnavailable}
            onChange={(e) => toggleAnalyzer("model", e.target.checked)}
          />
          <Field label="Model" hint={modelUnavailable ? (modelsReason ?? undefined) : undefined}>
            <Select
              aria-label="Model"
              value={model}
              disabled={modelUnavailable || !useModel}
              onChange={(e) => setModel(e.target.value)}
            >
              {modelUnavailable && <option value="">No encoder deployed</option>}
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Minimum score" hint="Spans scored below this are dropped.">
            <TextInput
              aria-label="Minimum score"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={minScore}
              onChange={(e) => setMinScore(e.target.value)}
            />
          </Field>
        </Card>
      </div>

      {available.length > 0 && (
        <div className="mt-4">
          <Toolbar onReset={() => setSelected([])} resetDisabled={filter.length === 0}>
            {available.map((ty) => {
              const on = selected.includes(ty.type);
              return (
                <button
                  key={ty.type}
                  type="button"
                  title={t(ty.description)}
                  aria-pressed={on}
                  onClick={() => toggleType(ty.type)}
                  className={cn(
                    "rounded-full border px-2.5 py-1 text-xs font-medium transition",
                    on
                      ? "border-accent bg-accent/10 text-accent"
                      : "border-border bg-card text-muted-foreground hover:text-foreground",
                  )}
                >
                  {ty.type}
                </button>
              );
            })}
          </Toolbar>
        </div>
      )}

      {error && (
        <Alert className="mt-4" tone="err">
          {error}
        </Alert>
      )}

      <div className="mt-4 space-y-4">
        {!result ? (
          <EmptyState
            icon={<ScanSearch className="h-5 w-5" />}
            title="No analysis yet"
            description="Paste text or try a sample, then run Detect."
          />
        ) : (
          <>
            <Card
              title="Highlighted text"
              subtitle={`${spans.length} ${t("spans")} · ${result.latency_ms.toFixed(0)} ms`}
              bodyClassName="space-y-4"
            >
              <div className="flex flex-wrap gap-2" aria-label={t("Legend")}>
                {Object.entries(result.counts).map(([type, count]) => (
                  <span
                    key={type}
                    className={cn("rounded px-2 py-0.5 text-xs font-medium ring-1", colorFor(type, typeOrder))}
                  >
                    {type} · {count}
                  </span>
                ))}
              </div>
              <p className="whitespace-pre-wrap rounded-md border border-border bg-muted/20 p-4 text-sm leading-7 text-foreground">
                {segmentText(analyzed, spans).map((seg, i) =>
                  seg.span ? (
                    <mark
                      key={i}
                      title={`${seg.span.type} · ${seg.span.score.toFixed(2)}`}
                      data-pii-type={seg.span.type}
                      className={cn("rounded px-0.5 ring-1", colorFor(seg.span.type, typeOrder))}
                    >
                      {seg.text}
                    </mark>
                  ) : (
                    <span key={i}>{seg.text}</span>
                  ),
                )}
              </p>
            </Card>
            <Table
              columns={columns}
              rows={spans}
              getRowKey={(s) => `${s.start}-${s.end}-${s.type}`}
              emptyLabel="No personal data found"
              emptyDescription="Try another analyzer or fewer entity filters."
            />
          </>
        )}
      </div>
    </div>
  );
}
