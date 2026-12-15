"use client";

import { useEffect, useMemo, useState } from "react";
import { Scissors } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { readSampleText, SamplePicker, type BuiltInSample } from "../patterns/SamplePicker";
import { StatTile } from "../patterns/StatTile";
import {
  Alert,
  Badge,
  Button,
  Card,
  ComingSoon,
  EmptyState,
  Field,
  Segmented,
  Select,
  Skeleton,
  TextArea,
  TextInput,
} from "../ui";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { ApiUnavailable } from "@/lib/api/core";
import { embeddingDeploymentNames, selectableDeployments } from "@/lib/api/helpers";
import { getDeployments, getFamilies, getStore } from "@/lib/api/serving";
import {
  chunkDocument,
  listChunkStrategies,
  type ChunkParamSchema,
  type ChunkResponse,
  type ChunkStrategy,
} from "@/lib/api/documents_chunk";

type InputKind = "text" | "markdown";

const isTextSample = (sample: { kind: string }) => sample.kind === "text";

export const SAMPLE_MARKDOWN = `# Master Services Agreement

This agreement is made between ACME GmbH (the "Provider") and Northwind SAS (the "Client"). It takes effect on 1 March 2026.

## 1. Services

The Provider delivers document processing services as described in Annex A. Service levels are measured monthly. Planned maintenance is announced five business days in advance.

## 2. Fees and payment

The Client pays a fixed monthly fee of 4,800.00 EUR. Invoices are payable within 30 days of issue. Late payments accrue interest at 1% per month.

### 2.1 Expenses

Pre-approved travel expenses are re-invoiced at cost. Receipts are attached to each invoice.

## 3. Confidentiality

Each party keeps the other party's confidential information secret. This obligation survives termination for five years.

## 4. Termination

Either party may terminate with 90 days' written notice. The Client may terminate immediately for a material breach that is not cured within 30 days.
`;

const BUILT_IN_SAMPLES: BuiltInSample[] = [
  {
    id: "master-services-agreement",
    title: "Master services agreement (markdown)",
    text: SAMPLE_MARKDOWN,
    filename: "master-services-agreement.md",
    mime: "text/markdown",
  },
];

const SIZE_KEYS = new Set(["size", "overlap", "max_size", "target_size"]);

function humanize(key: string): string {
  const words = key.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function defaultsOf(strategy: ChunkStrategy | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, schema] of Object.entries(strategy?.params_schema.properties ?? {})) {
    if (schema.default !== undefined && schema.default !== null) out[key] = schema.default;
  }
  return out;
}

function useEmbeddingDeployments(enabled: boolean): string[] {
  // An empty SWR key skips the fetch: only semantic chunking needs the list.
  const deployments = useAsync(enabled ? "documents-chunk-deployments" : "", getDeployments);
  const store = useAsync(enabled ? "documents-chunk-store" : "", getStore);
  const families = useAsync(enabled ? "families" : "", getFamilies);
  return useMemo(() => {
    if (!enabled) return [];
    const names = embeddingDeploymentNames(store.data, families.data);
    return selectableDeployments(deployments.data ?? [])
      .filter(
        (d) =>
          d.spec?.name &&
          (names.has(d.spec.name) || d.spec.launch?.runtime === "dense_embedding"),
      )
      .map((d) => d.spec?.name ?? "")
      .filter(Boolean);
  }, [enabled, deployments.data, store.data, families.data]);
}

export function Chunk({ active }: { active: boolean }) {
  const { t } = useI18n();
  const strategies = useAsync<ChunkStrategy[]>("documents-chunk-strategies", listChunkStrategies);
  const [inputKind, setInputKind] = useState<InputKind>("markdown");
  const [source, setSource] = useState("");
  const [strategyName, setStrategyName] = useState("markdown");
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [result, setResult] = useState<ChunkResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const strategy = useMemo(
    () => strategies.data?.find((s) => s.name === strategyName),
    [strategies.data, strategyName],
  );

  useEffect(() => {
    setParams(defaultsOf(strategy));
  }, [strategy]);

  const needsEmbeddings = Boolean(strategy?.needs_embeddings);
  const embeddingModels = useEmbeddingDeployments(active && needsEmbeddings);

  useEffect(() => {
    if (needsEmbeddings && !params.model && embeddingModels.length > 0) {
      setParams((p) => ({ ...p, model: embeddingModels[0] }));
    }
  }, [needsEmbeddings, embeddingModels, params.model]);

  async function run() {
    if (!strategy) return;
    setBusy(true);
    setError(null);
    try {
      const body = inputKind === "markdown" ? { markdown: source } : { text: source };
      setResult(await chunkDocument({ ...body, strategy: strategy.name, params }));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function loadSample(file: File) {
    const text = await readSampleText(file);
    setInputKind(file.type === "text/markdown" ? "markdown" : "text");
    setSource(text);
    setResult(null);
    setError(null);
  }

  if (strategies.error instanceof ApiUnavailable) {
    return (
      <div>
        <PageHeader title="Chunk" subtitle="Split parsed documents into retrieval-ready chunks." />
        <ComingSoon error={strategies.error} />
      </div>
    );
  }

  const semanticBlocked = needsEmbeddings && embeddingModels.length === 0;

  return (
    <div>
      <PageHeader
        title="Chunk"
        subtitle="Split parsed documents into retrieval-ready chunks."
        actions={
          <SamplePicker
            filter={isTextSample}
            builtIn={BUILT_IN_SAMPLES}
            onSelect={loadSample}
          />
        }
      />
      <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="space-y-5">
          <Card
            title="Input"
            actions={
              <Segmented<InputKind>
                value={inputKind}
                onChange={setInputKind}
                options={[
                  { value: "markdown", label: "Markdown" },
                  { value: "text", label: "Plain text" },
                ]}
              />
            }
          >
            <TextArea
              aria-label="Document text"
              rows={14}
              value={source}
              onChange={(e) => setSource(e.target.value)}
              placeholder="Paste text or markdown, or try a sample."
              className="font-mono text-xs"
            />
            <p className="mt-1.5 text-xs tabular-nums text-muted-foreground">
              {source.length.toLocaleString()} {t("characters")}
            </p>
          </Card>

          <Card title="Strategy">
            {strategies.loading ? (
              <Skeleton className="h-24 w-full" />
            ) : (
              <div className="space-y-4">
                <Field label="Strategy" htmlFor="chunk-strategy">
                  <Select
                    id="chunk-strategy"
                    value={strategyName}
                    onChange={(e) => setStrategyName(e.target.value)}
                  >
                    {(strategies.data ?? []).map((s) => (
                      <option key={s.name} value={s.name}>
                        {s.label}
                      </option>
                    ))}
                  </Select>
                </Field>
                {strategy && (
                  <p className="text-xs text-muted-foreground">{t(strategy.description)}</p>
                )}
                <div className="grid gap-3 sm:grid-cols-2">
                  {Object.entries(strategy?.params_schema.properties ?? {}).map(([key, schema]) => (
                    <ParamField
                      key={`${strategyName}-${key}`}
                      name={key}
                      schema={schema}
                      value={params[key]}
                      unit={String(params.unit ?? "chars")}
                      embeddingModels={embeddingModels}
                      onChange={(v) => setParams((p) => ({ ...p, [key]: v }))}
                    />
                  ))}
                </div>
                {semanticBlocked && (
                  <Alert tone="warn">
                    Semantic chunking needs an embedding deployment. Deploy an embedding model
                    first.
                  </Alert>
                )}
                <Button
                  onClick={run}
                  loading={busy}
                  disabled={!source.trim() || !strategy || semanticBlocked}
                  className="w-full"
                >
                  <Scissors className="h-4 w-4" />
                  {t("Chunk document")}
                </Button>
              </div>
            )}
          </Card>
        </div>

        <div className="space-y-5">
          {error && <Alert>{error}</Alert>}
          {result ? (
            <ChunkResults result={result} />
          ) : (
            <Card>
              <EmptyState
                icon={<Scissors className="h-5 w-5" />}
                title="No chunks yet"
                description="Paste a document, pick a strategy and run it to see where the boundaries fall."
              />
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function ParamField({
  name,
  schema,
  value,
  unit,
  embeddingModels,
  onChange,
}: {
  name: string;
  schema: ChunkParamSchema;
  value: unknown;
  unit: string;
  embeddingModels: string[];
  onChange: (value: unknown) => void;
}) {
  const { t } = useI18n();
  const id = `chunk-param-${name}`;
  const label = SIZE_KEYS.has(name) ? `${t(humanize(name))} (${t(unit)})` : humanize(name);

  if (name === "model") {
    return (
      <Field label={label} htmlFor={id} hint={schema.description} className="sm:col-span-2">
        <Select
          id={id}
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value || null)}
          disabled={embeddingModels.length === 0}
        >
          {embeddingModels.length === 0 && <option value="">No embedding deployment</option>}
          {embeddingModels.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </Select>
      </Field>
    );
  }
  if (schema.enum) {
    return (
      <Field label={label} htmlFor={id} hint={schema.description}>
        <Select id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)}>
          {schema.enum.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </Select>
      </Field>
    );
  }
  if (schema.type === "integer" || schema.type === "number") {
    return (
      <Field label={label} htmlFor={id} hint={schema.description}>
        <TextInput
          id={id}
          type="number"
          min={schema.minimum}
          max={schema.maximum}
          step={schema.type === "integer" ? 1 : "any"}
          value={value === undefined || value === null ? "" : String(value)}
          onChange={(e) => onChange(e.target.value === "" ? undefined : Number(e.target.value))}
        />
      </Field>
    );
  }
  return null;
}

function ChunkResults({ result }: { result: ChunkResponse }) {
  const { t } = useI18n();
  const { stats, chunks } = result;
  const peak = Math.max(1, ...stats.histogram.map((b) => b.count));
  return (
    <>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Chunks" value={stats.count.toLocaleString()} />
        <StatTile
          label="Average size"
          value={Math.round(stats.mean_chars).toLocaleString()}
          detail={`${t("median")} ${Math.round(stats.median_chars).toLocaleString()} ${t("chars")}`}
        />
        <StatTile
          label="Min / max"
          value={`${stats.min_chars.toLocaleString()} / ${stats.max_chars.toLocaleString()}`}
          detail={t("chars")}
        />
        <StatTile
          label="Est. tokens"
          value={stats.total_tokens_estimate.toLocaleString()}
          detail={`${stats.elapsed_ms.toLocaleString()} ms`}
        />
      </div>

      {stats.histogram.length > 0 && (
        <Card title="Size distribution" subtitle="Chunks per size range, in characters.">
          <div className="space-y-1.5">
            {stats.histogram.map((b) => (
              <div key={b.lo} className="flex items-center gap-3 text-xs">
                <span className="w-28 shrink-0 tabular-nums text-muted-foreground">
                  {b.lo === b.hi ? b.lo : `${b.lo}–${b.hi}`}
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full rounded-full bg-accent"
                    style={{ width: `${(b.count / peak) * 100}%` }}
                  />
                </div>
                <span className="w-8 shrink-0 text-right tabular-nums text-foreground">
                  {b.count}
                </span>
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="space-y-3" data-testid="chunk-list">
        {chunks.length === 0 && (
          <Card>
            <EmptyState title="No chunks" description="The input had no text to chunk." />
          </Card>
        )}
        {chunks.map((c) => (
          <article key={c.id} className="rounded-lg border border-border bg-card">
            <header className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-2 text-xs">
              <span className="font-mono font-medium text-foreground">{c.id}</span>
              <span className="tabular-nums text-muted-foreground">
                {c.start.toLocaleString()}–{c.end.toLocaleString()}
              </span>
              <span className="tabular-nums text-muted-foreground">
                {c.text.length.toLocaleString()} {t("chars")} · ~{c.tokens_estimate} {t("tokens")}
              </span>
              {c.page != null && <Badge>{`${t("Page")} ${c.page}`}</Badge>}
              {c.heading_path && c.heading_path.length > 0 && (
                <span
                  className="min-w-0 truncate text-muted-foreground"
                  title={c.heading_path.join(" › ")}
                >
                  {c.heading_path.join(" › ")}
                </span>
              )}
            </header>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words px-4 py-3 font-mono text-xs leading-relaxed text-foreground">
              {c.text}
            </pre>
          </article>
        ))}
      </div>
    </>
  );
}
