"use client";

import { useState } from "react";
import { FileText } from "lucide-react";
import { Alert, Button, Card, EmptyState, Field, Segmented, Select } from "@/components/ui";
import type { ModelPickerOption } from "@/lib/api";
import {
  summarizeDocument,
  type SourceInput,
  type SummarizeResult,
  type SummaryLength,
  type SummaryStyle,
} from "@/lib/api/documents_transform";
import { useI18n } from "@/lib/i18n";
import {
  LANGUAGES,
  ModelSelect,
  OutputActions,
  RunMeta,
  SourceField,
  Warnings,
  errorText,
  hasSource,
} from "./shared";

const STYLES: { value: SummaryStyle; label: string }[] = [
  { value: "brief", label: "Brief" },
  { value: "executive", label: "Executive" },
  { value: "bullet", label: "Bullets" },
  { value: "structured", label: "Key facts" },
];

const LENGTHS: { value: SummaryLength; label: string }[] = [
  { value: "short", label: "Short" },
  { value: "medium", label: "Medium" },
  { value: "long", label: "Long" },
];

function outputText(result: SummarizeResult): string {
  return result.key_facts ? JSON.stringify(result.key_facts, null, 2) : result.summary;
}

function KeyFacts({ facts }: { facts: Record<string, unknown> }) {
  const { t } = useI18n();
  return (
    <dl className="divide-y divide-border rounded-md border border-border">
      {Object.entries(facts).map(([key, value]) => (
        <div key={key} className="grid grid-cols-[10rem_1fr] gap-3 px-3 py-2 text-sm">
          <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            {t(key.replace(/_/g, " "))}
          </dt>
          <dd className="min-w-0 text-foreground">
            {Array.isArray(value) ? (
              value.length ? (
                <ul className="list-disc space-y-0.5 pl-4">
                  {value.map((item, i) => (
                    <li key={i}>
                      {item && typeof item === "object"
                        ? Object.values(item as Record<string, unknown>).join(": ")
                        : String(item)}
                    </li>
                  ))}
                </ul>
              ) : (
                <span className="text-muted-foreground">—</span>
              )
            ) : (
              String(value ?? "—")
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function SummarizePanel({ options }: { options: ModelPickerOption[] }) {
  const { t } = useI18n();
  const [source, setSource] = useState<SourceInput>({ text: "" });
  const [model, setModel] = useState("");
  const [style, setStyle] = useState<SummaryStyle>("brief");
  const [length, setLength] = useState<SummaryLength>("medium");
  const [language, setLanguage] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<SummarizeResult | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setResult(await summarizeDocument(source, { model, style, length, language }));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const err = error ? errorText(error, t) : null;
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card title="Document">
        <div className="space-y-4">
          <SourceField id="summarize-source" label="Source" value={source} onChange={setSource} />
          <Field label="Style">
            <Segmented value={style} onChange={setStyle} options={STYLES} />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Length">
              <Segmented value={length} onChange={setLength} options={LENGTHS} />
            </Field>
            <Field label="Output language" htmlFor="summarize-language">
              <Select
                id="summarize-language"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
              >
                <option value="auto">Same as document</option>
                {LANGUAGES.map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.label}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Field label="Model" htmlFor="summarize-model">
            <ModelSelect id="summarize-model" value={model} onChange={setModel} options={options} />
          </Field>
          <Button onClick={run} loading={busy} disabled={!model || !hasSource(source)}>
            Summarize
          </Button>
        </div>
      </Card>
      <Card
        title="Summary"
        actions={result ? <OutputActions text={outputText(result)} filename={result.key_facts ? "summary.json" : "summary.txt"} /> : undefined}
      >
        <div className="space-y-3">
          {err && <Alert tone={err.tone}>{err.message}</Alert>}
          {result ? (
            <>
              <RunMeta
                model={result.model}
                latencyMs={result.latency_ms}
                extra={[
                  t("{n} chunks", { n: result.chunks }),
                  t("{n} model calls", { n: result.calls }),
                ]}
              />
              <Warnings items={result.warnings} />
              {result.key_facts ? (
                <KeyFacts facts={result.key_facts} />
              ) : (
                <div className="whitespace-pre-wrap rounded-md border border-border bg-muted/20 p-4 text-sm leading-relaxed text-foreground">
                  {result.summary}
                </div>
              )}
            </>
          ) : (
            !err && (
              <EmptyState
                icon={<FileText className="h-5 w-5" />}
                title="No summary yet"
                description="Long documents are summarized in chunks that fit the model's context, then merged."
              />
            )
          )}
        </div>
      </Card>
    </div>
  );
}
