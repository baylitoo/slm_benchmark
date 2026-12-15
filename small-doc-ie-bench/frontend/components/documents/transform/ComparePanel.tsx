"use client";

import { useState } from "react";
import { GitCompare } from "lucide-react";
import { cn } from "@/lib/cn";
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  Field,
  Segmented,
  type BadgeTone,
} from "@/components/ui";
import type { ModelPickerOption } from "@/lib/api";
import {
  compareDocuments,
  type CompareResult,
  type DiffRow,
  type InlinePart,
  type SemanticChange,
  type SourceInput,
} from "@/lib/api/documents_transform";
import { useI18n } from "@/lib/i18n";
import { fetchSampleFile, getSample, type Sample } from "@/lib/samples";
import { SamplePicker } from "@/components/patterns/SamplePicker";
import { ModelSelect, RunMeta, SourceField, Warnings, errorText, hasSource } from "./shared";

const CATEGORY_TONE: Record<SemanticChange["category"], BadgeTone> = {
  amount: "warn",
  date: "info",
  party: "info",
  obligation: "err",
  other: "neutral",
};

function Inline({ parts, side }: { parts: InlinePart[]; side: "left" | "right" }) {
  return (
    <>
      {parts.map((p, i) => (
        <span
          key={i}
          className={cn(
            p.op === "delete" && "rounded-sm bg-rose-500/20 text-rose-700 line-through dark:text-rose-300",
            p.op === "insert" && "rounded-sm bg-emerald-500/20 text-emerald-700 dark:text-emerald-300",
          )}
          data-side={side}
        >
          {p.text}
        </span>
      ))}
    </>
  );
}

function Cell({ row, side }: { row: DiffRow; side: "left" | "right" }) {
  const unit = side === "left" ? row.left : row.right;
  if (!unit) return <td className="w-1/2 bg-muted/30 px-3 py-2" />;
  const tint =
    row.op === "removed"
      ? "bg-rose-500/10"
      : row.op === "added"
        ? "bg-emerald-500/10"
        : row.op === "changed"
          ? "bg-amber-500/5"
          : "";
  return (
    <td className={cn("w-1/2 whitespace-pre-wrap px-3 py-2 align-top", tint, row.op === "equal" && "text-muted-foreground")}>
      {row.op === "changed" ? (
        <Inline parts={side === "left" ? row.inline_left : row.inline_right} side={side} />
      ) : (
        unit.text
      )}
    </td>
  );
}

export function DiffTable({
  rows,
  focus,
  hideEqual,
}: {
  rows: DiffRow[];
  focus: string | null;
  hideEqual: boolean;
}) {
  const { t } = useI18n();
  const visible = hideEqual ? rows.filter((r) => r.op !== "equal") : rows;
  if (!visible.length) {
    return <EmptyState title="No differences" description="Both versions have the same content." />;
  }
  return (
    <div className="overflow-hidden rounded-md border border-border">
      <table className="w-full table-fixed text-sm">
        <thead className="bg-muted/40 text-left text-xs font-medium text-muted-foreground">
          <tr>
            <th className="w-1/2 px-3 py-2">{t("Original")}</th>
            <th className="w-1/2 border-l border-border px-3 py-2">{t("Revised")}</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {visible.map((row) => (
            <tr
              key={row.id}
              id={`hunk-${row.id}`}
              data-op={row.op}
              className={cn("[&>td+td]:border-l [&>td+td]:border-border", focus === row.id && "outline outline-2 -outline-offset-2 outline-accent")}
            >
              <Cell row={row} side="left" />
              <Cell row={row} side="right" />
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ChangeList({ changes, onFocus }: { changes: SemanticChange[]; onFocus: (id: string) => void }) {
  const { t } = useI18n();
  if (!changes.length) {
    return <p className="text-sm text-muted-foreground">{t("No material changes found.")}</p>;
  }
  return (
    <ul className="divide-y divide-border rounded-md border border-border">
      {changes.map((c, i) => (
        <li key={i} className="space-y-1 px-3 py-2 text-sm">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={CATEGORY_TONE[c.category] ?? "neutral"}>{c.category}</Badge>
            <span className="text-foreground">{c.description}</span>
          </div>
          {(c.before || c.after) && (
            <p className="text-xs text-muted-foreground">
              <span className="line-through">{c.before ?? "—"}</span> → <span className="text-foreground">{c.after ?? "—"}</span>
            </p>
          )}
          {c.hunks.length > 0 && (
            <div className="flex gap-1">
              {c.hunks.map((h) => (
                <button
                  key={h}
                  type="button"
                  className="rounded border border-border px-1.5 text-xs text-accent hover:bg-muted"
                  onClick={() => onFocus(h)}
                >
                  {h}
                </button>
              ))}
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}

const isFirstOfPair = (sample: Sample) => !!sample.pair && sample.id < sample.pair;
const pairTitle = () => "Service contract, version 1 and its amendment";

export function ComparePanel({ options }: { options: ModelPickerOption[] }) {
  const { t } = useI18n();
  const [original, setOriginal] = useState<SourceInput>({ text: "" });
  const [revised, setRevised] = useState<SourceInput>({ text: "" });
  const [granularity, setGranularity] = useState<"paragraph" | "sentence">("paragraph");
  const [model, setModel] = useState("");
  const [hideEqual, setHideEqual] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<CompareResult | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    setFocus(null);
    try {
      setResult(await compareDocuments(original, revised, { granularity, model: model || undefined }));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  async function loadPair(file: File, sample?: Sample) {
    const other = sample?.pair ? getSample(sample.pair) : undefined;
    if (!other) return;
    setOriginal({ text: "", file });
    setRevised({ text: "", file: await fetchSampleFile(other) });
    setResult(null);
    setError(null);
  }

  function focusHunk(id: string) {
    setHideEqual(false);
    setFocus(id);
    document.getElementById(`hunk-${id}`)?.scrollIntoView?.({ behavior: "smooth", block: "center" });
  }

  const err = error ? errorText(error, t) : null;
  return (
    <div className="space-y-5">
      <Card
        title="Versions"
        actions={
          <SamplePicker
            use="compare"
            filter={isFirstOfPair}
            titleOf={pairTitle}
            onSelect={loadPair}
          />
        }
      >
        <div className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            <SourceField id="compare-original" label="Original" value={original} onChange={setOriginal} rows={8} />
            <SourceField id="compare-revised" label="Revised" value={revised} onChange={setRevised} rows={8} />
          </div>
          <div className="flex flex-wrap items-end gap-4">
            <Field label="Compare by">
              <Segmented
                value={granularity}
                onChange={setGranularity}
                options={[
                  { value: "paragraph", label: "Paragraph" },
                  { value: "sentence", label: "Sentence" },
                ]}
              />
            </Field>
            <Field label="Change summary model" htmlFor="compare-model" className="min-w-[16rem]">
              <ModelSelect id="compare-model" value={model} onChange={setModel} options={options} optional />
            </Field>
            <Button onClick={run} loading={busy} disabled={!hasSource(original) || !hasSource(revised)}>
              Compare
            </Button>
          </div>
        </div>
      </Card>
      {err && <Alert tone={err.tone}>{err.message}</Alert>}
      {result ? (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="ok">{t("{n} added", { n: result.stats.added })}</Badge>
              <Badge tone="err">{t("{n} removed", { n: result.stats.removed })}</Badge>
              <Badge tone="warn">{t("{n} changed", { n: result.stats.changed })}</Badge>
              <span className="text-xs text-muted-foreground">
                {t("{pct}% similar", { pct: Math.round(result.stats.similarity * 100) })}
              </span>
              <RunMeta model={result.model} latencyMs={result.latency_ms} />
            </div>
            <Checkbox
              label="Only differences"
              checked={hideEqual}
              onChange={(e) => setHideEqual(e.target.checked)}
            />
          </div>
          <Warnings items={result.warnings} />
          {result.changes && (
            <Card title="Material changes" subtitle="Written by the model; each links to its diff hunk.">
              <ChangeList changes={result.changes} onFocus={focusHunk} />
            </Card>
          )}
          <DiffTable rows={result.rows} focus={focus} hideEqual={hideEqual} />
        </>
      ) : (
        !err && (
          <EmptyState
            icon={<GitCompare className="h-5 w-5" />}
            title="Nothing compared yet"
            description="Paste or upload two versions. The diff is exact; pick a model to also list material changes (amounts, dates, parties, obligations)."
          />
        )
      )}
    </div>
  );
}
