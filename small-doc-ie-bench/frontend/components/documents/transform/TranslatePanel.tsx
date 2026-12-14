"use client";

import { useState } from "react";
import { Languages } from "lucide-react";
import { Alert, Badge, Button, Card, Checkbox, EmptyState, Field, Select, TextArea } from "@/components/ui";
import type { ModelPickerOption } from "@/lib/api";
import {
  translateDocument,
  type SourceInput,
  type TranslateResult,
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

export function TranslatePanel({ options }: { options: ModelPickerOption[] }) {
  const { t } = useI18n();
  const [source, setSource] = useState<SourceInput>({ text: "" });
  const [model, setModel] = useState("");
  const [from, setFrom] = useState("auto");
  const [target, setTarget] = useState("en");
  const [preserve, setPreserve] = useState(true);
  const [glossary, setGlossary] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<TranslateResult | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      const terms = glossary
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      setResult(
        await translateDocument(source, {
          model,
          source: from,
          target,
          preserveFormatting: preserve,
          glossary: terms,
        }),
      );
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const err = error ? errorText(error, t) : null;
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card title="Source">
        <div className="space-y-4">
          <SourceField id="translate-source" label="Text" value={source} onChange={setSource} />
          <div className="grid grid-cols-2 gap-3">
            <Field label="From" htmlFor="translate-from">
              <Select id="translate-from" value={from} onChange={(e) => setFrom(e.target.value)}>
                <option value="auto">Detect automatically</option>
                {LANGUAGES.map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.label}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="To" htmlFor="translate-to">
              <Select id="translate-to" value={target} onChange={(e) => setTarget(e.target.value)}>
                {LANGUAGES.map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.label}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Field
            label="Glossary"
            htmlFor="translate-glossary"
            hint="One term per line. These stay exactly as written (product names, legal terms)."
          >
            <TextArea
              id="translate-glossary"
              rows={3}
              value={glossary}
              onChange={(e) => setGlossary(e.target.value)}
            />
          </Field>
          <Checkbox
            label="Preserve formatting (markdown, line breaks, code blocks)"
            checked={preserve}
            onChange={(e) => setPreserve(e.target.checked)}
          />
          <Field label="Model" htmlFor="translate-model">
            <ModelSelect id="translate-model" value={model} onChange={setModel} options={options} />
          </Field>
          <Button onClick={run} loading={busy} disabled={!model || !hasSource(source)}>
            Translate
          </Button>
        </div>
      </Card>
      <Card
        title="Translation"
        actions={
          result ? (
            <OutputActions text={result.translation} filename={`translation.${result.target_language}.txt`} />
          ) : undefined
        }
      >
        <div className="space-y-3">
          {err && <Alert tone={err.tone}>{err.message}</Alert>}
          {result ? (
            <>
              <RunMeta
                model={result.model}
                latencyMs={result.latency_ms}
                extra={[t("{n} chunks", { n: result.chunks })]}
              />
              <Warnings items={result.warnings} />
              {result.glossary.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {result.glossary.map((g) => (
                    <Badge key={g.term} tone={g.preserved ? "ok" : "warn"}>
                      {g.term} {g.output_count}/{g.source_count}
                    </Badge>
                  ))}
                </div>
              )}
              <div className="whitespace-pre-wrap rounded-md border border-border bg-muted/20 p-4 text-sm leading-relaxed text-foreground">
                {result.translation}
              </div>
            </>
          ) : (
            !err && (
              <EmptyState
                icon={<Languages className="h-5 w-5" />}
                title="No translation yet"
                description="Long texts are translated in chunks and reassembled with their original layout."
              />
            )
          )}
        </div>
      </Card>
    </div>
  );
}
