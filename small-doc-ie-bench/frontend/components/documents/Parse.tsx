"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Columns2, FileText, Play, Upload } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { Table, type Column } from "../patterns/Table";
import { Alert, Badge, Button, Card, EmptyState, Field, Segmented, Select, TextInput } from "../ui";
import { useAsync } from "@/lib/useAsync";
import { useI18n } from "@/lib/i18n";
import { ModelLoading } from "@/lib/api/core";
import { deploymentServesAny, transcriptionDeploymentNames } from "@/lib/api/helpers";
import { getDeployments, getFamilies, getStore } from "@/lib/api/serving";
import {
  AUDIO_SUFFIXES,
  clock,
  fileSuffix,
  isAudioFile,
  listParseStrategies,
  parseDocument,
  type ParseBlock,
  type ParseResult,
  type ParseStrategy,
} from "@/lib/api/documents_parse";

type Mode = "single" | "compare";
type OutputTab = "text" | "markdown" | "blocks" | "json";
type PageBlock = ParseBlock & { page: number };

interface RunSlot {
  strategy: string;
  result?: ParseResult;
  error?: string;
}

const ACCEPT = [".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".txt", ...AUDIO_SUFFIXES].join(",");
const TRANSCRIBE = "transcribe";
const MAX_LOAD_RETRIES = 6;

/** Speech-to-text deployments, for an audio file. */
function useSpeechModels(): string[] {
  const deployments = useAsync("documents-parse-deployments", () => getDeployments().catch(() => []));
  const store = useAsync("documents-parse-store", () => getStore().catch(() => []));
  const families = useAsync("documents-parse-families", () => getFamilies().catch(() => []));
  return useMemo(() => {
    const speech = transcriptionDeploymentNames(store.data, families.data);
    return (deployments.data ?? [])
      .filter((d) => deploymentServesAny(d, speech))
      .map((d) => d.spec?.name ?? "")
      .filter(Boolean);
  }, [deployments.data, store.data, families.data]);
}

/** Parse, waiting while a cold speech model loads. */
async function parseWaiting(
  file: File,
  options: Parameters<typeof parseDocument>[1],
  onWait: (message: string | null) => void,
): Promise<ParseResult> {
  for (let attempt = 0; ; attempt++) {
    try {
      const result = await parseDocument(file, options);
      onWait(null);
      return result;
    } catch (e) {
      if (!(e instanceof ModelLoading) || attempt >= MAX_LOAD_RETRIES) throw e;
      const wait = Math.min(Math.max(e.etaSeconds, 2), 15);
      onWait(`Model ${e.deployment} is starting, retrying in ${Math.ceil(wait)}s…`);
      await new Promise((r) => setTimeout(r, wait * 1000));
    }
  }
}

/** Why a strategy can't run on this file, or null when it can. */
function blockedReason(s: ParseStrategy, file: File | null): string | null {
  if (!s.available) return s.reason || "Unavailable";
  if (file && !s.accepts.includes(fileSuffix(file.name))) return "Does not read this file type";
  return null;
}

function firstUsable(strategies: ParseStrategy[], file: File | null, exclude?: string): string {
  const usable = strategies.filter((s) => !blockedReason(s, file) && s.id !== exclude);
  return (usable.find((s) => s.default) ?? usable[0])?.id ?? "";
}

export function Parse({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const strategies = useAsync("documents-parse-strategies", listParseStrategies);
  const list = useMemo(() => strategies.data ?? [], [strategies.data]);
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>("single");
  const [left, setLeft] = useState("");
  const [right, setRight] = useState("");
  const [pages, setPages] = useState("");
  const [language, setLanguage] = useState("");
  const [running, setRunning] = useState(false);
  const [slots, setSlots] = useState<RunSlot[]>([]);
  const [waiting, setWaiting] = useState<string | null>(null);
  const speechModels = useSpeechModels();
  const [speechModel, setSpeechModel] = useState("");
  const audio = isAudioFile(file);
  useEffect(() => {
    if (speechModels.length && !speechModels.includes(speechModel)) setSpeechModel(speechModels[0]);
  }, [speechModels, speechModel]);
  // Bumped on every run and file change; a finishing run only writes results if it is still current.
  const runId = useRef(0);

  // Keep both picks on strategies that can read the current file.
  useEffect(() => {
    if (!list.length) return;
    const ok = (id: string) => list.some((s) => s.id === id && !blockedReason(s, file));
    const nextLeft = ok(left) ? left : firstUsable(list, file);
    if (nextLeft !== left) setLeft(nextLeft);
    if (!ok(right) || right === nextLeft) setRight(firstUsable(list, file, nextLeft));
  }, [list, file, left, right]);

  const chosen = audio ? [TRANSCRIBE] : (mode === "compare" ? [left, right] : [left]).filter(Boolean);
  const canRun =
    Boolean(file) && (audio || chosen.length === (mode === "compare" ? 2 : 1)) && !running;

  async function run() {
    if (!file || !canRun) return;
    const id = ++runId.current;
    setRunning(true);
    setSlots(chosen.map((strategy) => ({ strategy })));
    const settled = await Promise.allSettled(
      audio
        ? [parseWaiting(file, { strategy: TRANSCRIBE, language, model: speechModel || undefined }, setWaiting)]
        : chosen.map((strategy) => parseDocument(file, { strategy, pages, language })),
    );
    if (id !== runId.current) return;
    setSlots(
      settled.map((outcome, i) =>
        outcome.status === "fulfilled"
          ? { strategy: chosen[i], result: outcome.value }
          : {
              strategy: chosen[i],
              error: outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason),
            },
      ),
    );
    setRunning(false);
  }

  const label = (id: string) =>
    id === TRANSCRIBE ? t("Transcript") : (list.find((s) => s.id === id)?.label ?? id);

  function pickFile(next: File | null) {
    runId.current += 1;
    setFile(next);
    setSlots([]);
    setRunning(false);
  }

  return (
    <div>
      <PageHeader
        title="Parse"
        subtitle="Turn PDFs and images into text, markdown and layout, or audio into a timed transcript."
        actions={
          <Button onClick={run} disabled={!canRun} loading={running}>
            <Play className="h-4 w-4" /> {t("Run parse")}
          </Button>
        }
      />

      <Card icon={<FileText className="h-5 w-5" />} title="Document" className="mb-4">
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="File" required hint="PDF, PNG, JPEG, TIFF, plain text, or audio (WAV, MP3, M4A, Ogg, WebM).">
            <div className="flex h-10 items-center gap-2">
              <input
                ref={fileInput}
                type="file"
                accept={ACCEPT}
                className="hidden"
                aria-label="Document file"
                onChange={(e) => pickFile(e.target.files?.[0] ?? null)}
              />
              <Button type="button" variant="secondary" size="sm" onClick={() => fileInput.current?.click()}>
                <Upload className="h-3.5 w-3.5" /> {t("Choose file")}
              </Button>
              <SamplePicker use="parse" align="left" onSelect={pickFile} />
              <span className="truncate text-xs text-muted-foreground">
                {file ? file.name : t("No file selected")}
              </span>
            </div>
          </Field>
          {audio ? (
            <SpeechFields
              models={speechModels}
              model={speechModel}
              onModel={setSpeechModel}
              language={language}
              onLanguage={setLanguage}
            />
          ) : (
          <>
          <Field label="Mode">
            <div className="flex h-10 items-center">
              <Segmented<Mode>
                value={mode}
                onChange={setMode}
                options={[
                  { value: "single", label: "Single strategy", icon: FileText },
                  { value: "compare", label: "Compare two", icon: Columns2 },
                ]}
              />
            </div>
          </Field>
          <StrategyField
            label={mode === "compare" ? "Strategy A" : "Strategy"}
            value={left}
            onChange={setLeft}
            list={list}
            file={file}
          />
          {mode === "compare" ? (
            <StrategyField label="Strategy B" value={right} onChange={setRight} list={list} file={file} />
          ) : (
            <div className="hidden md:block" />
          )}
          <Field label="Pages" hint="Empty = every page. Example: 1-3,5">
            <TextInput value={pages} onChange={(e) => setPages(e.target.value)} placeholder="1-3,5" aria-label="Pages" />
          </Field>
          <Field label="Language" hint="OCR language hint, e.g. eng or fra. Empty = server default.">
            <TextInput
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder="eng"
              aria-label="Language"
            />
          </Field>
          </>
          )}
        </div>
        {waiting && (
          <Alert tone="info" className="mt-3">
            {waiting}
          </Alert>
        )}
      </Card>

      {slots.length > 0 ? (
        <div className={slots.length > 1 ? "grid gap-4 xl:grid-cols-2" : undefined}>
          {slots.map((slot) => (
            <ResultPanel key={slot.strategy} title={label(slot.strategy)} slot={slot} running={running} />
          ))}
        </div>
      ) : (
        <StrategyCatalog list={list} loading={strategies.loading} error={strategies.error} />
      )}
    </div>
  );
}

function SpeechFields({
  models,
  model,
  onModel,
  language,
  onLanguage,
}: {
  models: string[];
  model: string;
  onModel: (name: string) => void;
  language: string;
  onLanguage: (code: string) => void;
}) {
  return (
    <>
      <Field label="Speech model" hint="Audio is transcribed: one segment per pause, with its time range.">
        {models.length ? (
          <Select value={model} onChange={(e) => onModel(e.target.value)} aria-label="Speech model">
            {models.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </Select>
        ) : (
          <Alert tone="warn">
            No speech model is deployed. Add ggml-org/cohere-transcribe-2.0-nano-GGUF from Models, then deploy it.
          </Alert>
        )}
      </Field>
      <Field label="Language" hint="ISO code such as nl, fr or en. Empty = detected.">
        <TextInput
          value={language}
          onChange={(e) => onLanguage(e.target.value)}
          placeholder="nl"
          aria-label="Language"
        />
      </Field>
    </>
  );
}

function StrategyField({
  label,
  value,
  onChange,
  list,
  file,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  list: ParseStrategy[];
  file: File | null;
}) {
  const { t } = useI18n();
  const current = list.find((s) => s.id === value);
  return (
    <Field label={label}>
      <Select value={value} onChange={(e) => onChange(e.target.value)} aria-label={label}>
        {!value && <option value="">{t("No strategy can read this file")}</option>}
        {list.map((s) => {
          const blocked = blockedReason(s, file);
          return (
            <option key={s.id} value={s.id} disabled={Boolean(blocked)} title={blocked ? t(blocked) : undefined}>
              {blocked ? `${s.label} (${t("unavailable")})` : s.label}
            </option>
          );
        })}
      </Select>
      {current && <p className="mt-1 text-xs text-muted-foreground">{t(current.description)}</p>}
    </Field>
  );
}

function returnsOf(s: ParseStrategy): string[] {
  const out = ["Text"];
  if (s.outputs.layout) out.push("Layout boxes");
  if (s.outputs.markdown === "native") out.push("Markdown");
  if (s.outputs.markdown === "derived") out.push("Markdown (from layout)");
  if (s.outputs.confidence) out.push("Confidence");
  return out;
}

function StrategyCatalog({
  list,
  loading,
  error,
}: {
  list: ParseStrategy[];
  loading: boolean;
  error: unknown;
}) {
  const { t } = useI18n();
  const columns: Column<ParseStrategy>[] = [
    {
      key: "strategy",
      header: "Strategy",
      render: (s) => (
        <div className="min-w-0">
          <div className="font-medium text-foreground">{s.label}</div>
          <div className="text-xs text-muted-foreground">{t(s.description)}</div>
        </div>
      ),
    },
    {
      key: "engine",
      header: "Engine",
      render: (s) => t(s.engine === "served_model" ? "Served model" : "Library"),
    },
    { key: "reads", header: "Reads", render: (s) => <span className="text-xs">{s.accepts.join(" ")}</span> },
    {
      key: "returns",
      header: "Returns",
      render: (s) => (
        <div className="flex flex-wrap gap-1">
          {returnsOf(s).map((r) => (
            <Badge key={r}>{r}</Badge>
          ))}
        </div>
      ),
    },
    {
      key: "status",
      header: "Status",
      render: (s) =>
        s.available ? (
          <Badge tone="ok">Available</Badge>
        ) : (
          <div className="max-w-xs">
            <Badge tone="warn">Unavailable</Badge>
            {s.reason && <p className="mt-1 text-xs text-muted-foreground">{s.reason}</p>}
          </div>
        ),
    },
  ];
  return (
    <Card title="Strategies" subtitle="What each parser returns and whether it can run on this server.">
      <Table
        columns={columns}
        rows={loading ? null : list}
        loading={loading}
        error={error}
        getRowKey={(s) => s.id}
        emptyLabel="No parsing strategies"
      />
    </Card>
  );
}

function ResultPanel({ title, slot, running }: { title: string; slot: RunSlot; running: boolean }) {
  const { t } = useI18n();
  const [tab, setTab] = useState<OutputTab>("text");
  const [page, setPage] = useState("all");
  const result = slot.result;

  if (!result) {
    return (
      <Card title={title}>
        {slot.error ? <Alert>{slot.error}</Alert> : <EmptyState title={running ? "Parsing…" : "No result"} />}
      </Card>
    );
  }

  const selected = page === "all" ? null : (result.pages.find((p) => String(p.page) === page) ?? null);
  const text = selected ? selected.text : result.text;
  const markdown = selected ? selected.markdown : result.markdown;
  const blocks: PageBlock[] = (selected ? [selected] : result.pages).flatMap((p) =>
    p.blocks.map((b) => ({ ...b, page: p.page })),
  );

  return (
    <Card
      title={title}
      actions={
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone="info">{`${result.latency_ms} ms`}</Badge>
          {result.cache_hit && <Badge>Cached</Badge>}
          {result.quality.low_quality && <Badge tone="warn">Low quality</Badge>}
        </div>
      }
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <Segmented<OutputTab>
          value={tab}
          onChange={setTab}
          options={[
            { value: "text", label: "Text" },
            { value: "markdown", label: "Markdown" },
            { value: "blocks", label: "Blocks" },
            { value: "json", label: "JSON" },
          ]}
        />
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="tabular-nums">
            {t("{pages} pages · {blocks} blocks · {chars} chars", {
              pages: result.page_count,
              blocks: result.quality.block_count,
              chars: result.quality.character_count,
            })}
          </span>
          <Select
            value={page}
            onChange={(e) => setPage(e.target.value)}
            aria-label="Page"
            className="h-8 w-32 text-xs"
          >
            <option value="all">All pages</option>
            {result.pages.map((p) => (
              <option key={p.page} value={String(p.page)}>
                {p.start_s != null
                  ? `${clock(p.start_s)}–${clock(p.end_s)}`
                  : t("Page {n}", { n: p.page })}
              </option>
            ))}
          </Select>
        </div>
      </div>
      {tab === "text" && <Output value={text} empty="No text on this selection." />}
      {tab === "markdown" && <Output value={markdown} empty="This strategy returns no markdown." />}
      {tab === "blocks" && <BlocksTable blocks={blocks} />}
      {tab === "json" && <Output value={JSON.stringify(selected ?? result, null, 2)} empty="No result" />}
    </Card>
  );
}

function Output({ value, empty }: { value: string | null; empty: string }) {
  if (!value) return <EmptyState title={empty} />;
  return (
    <pre className="scroll-thin max-h-[480px] overflow-auto whitespace-pre-wrap rounded-md border border-border bg-muted/30 p-3 font-mono text-xs leading-relaxed text-foreground">
      {value}
    </pre>
  );
}

function BlocksTable({ blocks }: { blocks: PageBlock[] }) {
  const columns: Column<PageBlock>[] = [
    { key: "page", header: "Page", render: (b) => b.page, sortAccessor: (b) => b.page, className: "w-14" },
    {
      key: "kind",
      header: "Kind",
      render: (b) => <Badge>{b.kind.replace("_", " ")}</Badge>,
      sortAccessor: (b) => b.kind,
    },
    { key: "text", header: "Text", render: (b) => <span className="line-clamp-2 text-xs">{b.text}</span> },
    {
      key: "bbox",
      header: "Box (x0, y0, x1, y1)",
      render: (b) => (
        <span className="font-mono text-xs text-muted-foreground">
          {b.bbox ? b.bbox.map((v) => Math.round(v)).join(", ") : "—"}
        </span>
      ),
    },
    {
      key: "confidence",
      header: "Confidence",
      render: (b) => (b.confidence == null ? "—" : `${Math.round(b.confidence * 100)}%`),
      sortAccessor: (b) => b.confidence,
    },
  ];
  return (
    <div className="scroll-thin max-h-[480px] overflow-auto">
      <Table columns={columns} rows={blocks} getRowKey={(b, i) => `${b.id}-${i}`} emptyLabel="No blocks on this selection" />
    </div>
  );
}
