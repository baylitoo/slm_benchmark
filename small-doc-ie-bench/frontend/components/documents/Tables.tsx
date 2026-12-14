"use client";

import { useMemo, useState } from "react";
import { Check, Copy, Download, FileUp, Table2 } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { Alert, Badge, Button, Card, Checkbox, EmptyState, Field, Select, TextInput } from "../ui";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import {
  extractTables,
  getTableStrategies,
  tableToCsv,
  tableToMarkdown,
  type ExtractedTable,
  type TableStrategy,
  type TablesResponse,
} from "@/lib/api/documents_tables";

const STRATEGY_LABELS: Record<TableStrategy, string> = {
  geometry: "Text layer (geometry)",
  ocr_layout: "OCR layout",
  vlm: "Vision model",
};

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.tif,.tiff";

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function baseName(filename: string): string {
  return filename.replace(/\.[^.]+$/, "") || "document";
}

export function Tables({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const strategies = useAsync("documents-tables-strategies", getTableStrategies);
  const [file, setFile] = useState<File | null>(null);
  const [strategy, setStrategy] = useState<TableStrategy>("geometry");
  const [pages, setPages] = useState("");
  const [ocrBackend, setOcrBackend] = useState("");
  const [model, setModel] = useState("");
  const [mergePages, setMergePages] = useState(true);
  const [normalizeNumbers, setNormalizeNumbers] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TablesResponse | null>(null);

  const info = useMemo(
    () => strategies.data?.find((s) => s.name === strategy),
    [strategies.data, strategy],
  );

  async function run() {
    if (!file) return;
    setRunning(true);
    setError(null);
    try {
      setResult(
        await extractTables(file, {
          strategy,
          pages,
          ocrBackend: strategy === "ocr_layout" ? ocrBackend || undefined : undefined,
          model: strategy === "vlm" ? model : undefined,
          mergePages,
          normalizeNumbers,
        }),
      );
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  const stem = baseName(result?.filename ?? file?.name ?? "document");

  return (
    <div>
      <PageHeader
        title="Tables"
        subtitle="Pull tables out of documents as clean CSV or JSON."
        actions={
          <>
            <SamplePicker
              use="tables"
              onSelect={(picked) => {
                setFile(picked);
                setResult(null);
              }}
            />
            {result && result.tables.length > 0 ? (
              <Button
                variant="secondary"
                onClick={() =>
                  download(`${stem}-tables.json`, JSON.stringify(result, null, 2), "application/json")
                }
              >
                <Download className="h-4 w-4" />
                {t("Download JSON")}
              </Button>
            ) : null}
          </>
        }
      />

      <Card className="mb-5" bodyClassName="p-0">
        <div className="grid gap-4 p-5 md:grid-cols-2 lg:grid-cols-4">
          <Field label="Document" htmlFor="tables-file" hint="PDF or image">
            <label
              htmlFor="tables-file"
              className="flex h-10 cursor-pointer items-center gap-2 rounded-md border border-dashed border-input bg-card px-3 text-sm text-muted-foreground hover:border-accent"
            >
              <FileUp className="h-4 w-4 shrink-0" />
              <span className="truncate">{file ? file.name : t("Choose a file")}</span>
            </label>
            <input
              id="tables-file"
              type="file"
              accept={ACCEPT}
              className="sr-only"
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setResult(null);
              }}
            />
          </Field>
          <Field label="Strategy" htmlFor="tables-strategy">
            <Select
              id="tables-strategy"
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as TableStrategy)}
            >
              {(Object.keys(STRATEGY_LABELS) as TableStrategy[]).map((name) => {
                const s = strategies.data?.find((x) => x.name === name);
                const unavailable = s ? !s.available : false;
                // vlm availability reflects only the default model; a custom one can still be typed.
                const note = name === "vlm" ? "default model unavailable" : "unavailable";
                return (
                  <option key={name} value={name} disabled={unavailable && name !== "vlm"}>
                    {unavailable ? `${t(STRATEGY_LABELS[name])} (${t(note)})` : STRATEGY_LABELS[name]}
                  </option>
                );
              })}
            </Select>
          </Field>
          <Field label="Pages" htmlFor="tables-pages" hint="e.g. 1,3-5 — empty for all">
            <TextInput
              id="tables-pages"
              value={pages}
              placeholder="All pages"
              onChange={(e) => setPages(e.target.value)}
            />
          </Field>
          {strategy === "ocr_layout" && (
            <Field label="OCR engine" htmlFor="tables-ocr">
              <Select id="tables-ocr" value={ocrBackend} onChange={(e) => setOcrBackend(e.target.value)}>
                <option value="">{t("Default")}</option>
                {(info?.options ?? []).map((o) => (
                  <option key={o} value={o}>
                    {o}
                  </option>
                ))}
              </Select>
            </Field>
          )}
          {strategy === "vlm" && (
            <Field label="Vision model" htmlFor="tables-model" hint="A deployed vision OCR model">
              <TextInput
                id="tables-model"
                value={model}
                placeholder={info?.options[0] ?? ""}
                onChange={(e) => setModel(e.target.value)}
              />
            </Field>
          )}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border px-5 py-4">
          <div className="flex flex-wrap gap-5">
            <Checkbox
              label="Merge tables continuing across pages"
              checked={mergePages}
              onChange={(e) => setMergePages(e.target.checked)}
            />
            <Checkbox
              label="Normalize numbers (1 234,56 → 1234.56)"
              checked={normalizeNumbers}
              onChange={(e) => setNormalizeNumbers(e.target.checked)}
            />
          </div>
          <Button onClick={run} disabled={!file} loading={running}>
            <Table2 className="h-4 w-4" />
            {t("Extract tables")}
          </Button>
        </div>
        {info && (
          <p className="border-t border-border px-5 py-3 text-xs text-muted-foreground">
            {t(info.description)}
            {info.detail ? ` — ${info.detail}` : ""}
          </p>
        )}
      </Card>

      {error && <Alert className="mb-5">{error}</Alert>}

      {result === null ? (
        <EmptyState
          icon={<Table2 className="h-5 w-5" />}
          title="No tables yet"
          description="Upload a document and pick a strategy to extract its tables."
        />
      ) : result.tables.length === 0 ? (
        <EmptyState
          icon={<Table2 className="h-5 w-5" />}
          title="No tables found"
          description="Try another strategy: OCR layout for scans, a vision model for complex layouts."
        />
      ) : (
        <div className="space-y-5">
          <p className="text-sm text-muted-foreground">
            {result.tables.length} {t(result.tables.length === 1 ? "table found" : "tables found")}
          </p>
          {result.tables.map((table, i) => (
            <TableCard key={i} index={i + 1} table={table} stem={stem} />
          ))}
        </div>
      )}
    </div>
  );
}

function TableCard({ index, table, stem }: { index: number; table: ExtractedTable; stem: string }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState<"csv" | "md" | null>(null);
  const pages = table.pages.length > 0 ? table.pages : [table.page];
  const tone = table.confidence >= 0.8 ? "ok" : table.confidence >= 0.5 ? "warn" : "err";

  async function copy(kind: "csv" | "md") {
    await navigator.clipboard?.writeText(kind === "csv" ? tableToCsv(table) : tableToMarkdown(table));
    setCopied(kind);
    window.setTimeout(() => setCopied(null), 1500);
  }

  return (
    <Card
      title={`${t("Table")} ${index}`}
      subtitle={`${t(pages.length > 1 ? "Pages" : "Page")} ${pages.join(", ")} · ${table.header.length} ${t("columns")} · ${table.rows.length} ${t("rows")}`}
      actions={
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={tone}>
            {t("Confidence")} {Math.round(table.confidence * 100)}%
          </Badge>
          <Badge>{t(STRATEGY_LABELS[table.strategy])}</Badge>
        </div>
      }
    >
      <div className="mb-3 flex flex-wrap gap-2">
        <Button size="sm" variant="secondary" onClick={() => void copy("csv")}>
          {copied === "csv" ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
          {t("Copy CSV")}
        </Button>
        <Button size="sm" variant="secondary" onClick={() => void copy("md")}>
          {copied === "md" ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
          {t("Copy markdown")}
        </Button>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => download(`${stem}-table-${index}.csv`, tableToCsv(table), "text/csv")}
        >
          <Download className="h-4 w-4" />
          {t("Download CSV")}
        </Button>
      </div>
      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr>
              {table.header.map((cell, c) => (
                <th
                  key={c}
                  className="whitespace-nowrap border-b border-border bg-muted/40 px-3 py-2 text-left text-xs font-medium text-muted-foreground"
                >
                  {cell}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, r) => (
              <tr key={r} className="border-b border-border last:border-0">
                {row.map((cell, c) => (
                  <td key={c} className="px-3 py-2 align-top text-foreground">
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
