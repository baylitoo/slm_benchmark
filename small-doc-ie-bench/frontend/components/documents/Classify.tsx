"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, FileStack, Plus, Tags, Trash2, Upload } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { Table, type Column } from "../patterns/Table";
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  ComingSoon,
  EmptyState,
  Field,
  IconButton,
  Segmented,
  Select,
  TextArea,
  TextInput,
} from "../ui";
import {
  deploymentModelType,
  fileToBase64,
  decisionDeploymentNames,
  getDeployments,
  getStore,
  isLiveDeployment,
  renderDocument,
} from "@/lib/api";
import {
  classifyDocument,
  downloadPdf,
  getClassifyPresets,
  splitDocument,
  type ClassLabel,
  type ClassifierBackend,
  type ClassifyResponse,
  type LabelScore,
  type SplitResponse,
  type SplitSegment,
} from "@/lib/api/documents_classify";
import { useAsync } from "@/lib/useAsync";
import { toUserMessage } from "@/lib/errors";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/cn";

type Mode = "classify" | "split";

// Static class strings so Tailwind keeps them; cycled per segment.
const SEGMENT_TONES = [
  "border-sky-500/60 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  "border-emerald-500/60 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  "border-amber-500/60 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  "border-violet-500/60 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  "border-rose-500/60 bg-rose-500/10 text-rose-700 dark:text-rose-300",
  "border-teal-500/60 bg-teal-500/10 text-teal-700 dark:text-teal-300",
];

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.tif,.tiff,.txt";
const SUBTITLE = "Recognize document types and split mixed PDF bundles into single documents.";

function pct(score: number): string {
  return `${Math.round(score * 100)}%`;
}

export function Classify({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const presets = useAsync("classify-presets", getClassifyPresets);
  const deployments = useAsync("deployments", getDeployments);
  const store = useAsync("store", getStore);

  const [mode, setMode] = useState<Mode>("classify");
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [labels, setLabels] = useState<ClassLabel[]>([]);
  const [backend, setBackend] = useState<ClassifierBackend>("rules");
  const [model, setModel] = useState("");
  const [multiLabel, setMultiLabel] = useState(false);
  const [perPage, setPerPage] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [classified, setClassified] = useState<ClassifyResponse | null>(null);
  const [split, setSplit] = useState<SplitResponse | null>(null);
  const [thumbs, setThumbs] = useState<string[] | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const runId = useRef(0);

  const preset = presets.data?.[0];
  const seeded = useRef(false);
  useEffect(() => {
    if (preset && !seeded.current) {
      seeded.current = true;
      setLabels(preset.labels);
    }
  }, [preset]);

  const models = useMemo(() => {
    const wanted = backend === "encoder" ? "encoder" : "chat";
    const decisionNames = decisionDeploymentNames(store.data);
    return (deployments.data ?? [])
      .filter(
        (r) =>
          isLiveDeployment(r) &&
          deploymentModelType(r, undefined, undefined, decisionNames) === wanted,
      )
      .map((r) => r.spec?.name)
      .filter((name): name is string => !!name);
  }, [deployments.data, store.data, backend]);

  useEffect(() => {
    if (backend !== "rules" && !models.includes(model)) setModel(models[0] ?? "");
  }, [backend, models, model]);

  const isPdf = !!file && file.name.toLowerCase().endsWith(".pdf");
  const validLabels = labels.filter((l) => l.name.trim());
  const canRun =
    !busy &&
    validLabels.length >= 2 &&
    (backend === "rules" || !!model) &&
    (mode === "split" ? isPdf : !!file || !!text.trim());

  async function run() {
    // Late thumbnail renders from an earlier run must not paint this one.
    const thisRun = ++runId.current;
    setBusy(true);
    setError(null);
    setClassified(null);
    setSplit(null);
    setThumbs(null);
    try {
      const content = file ? await fileToBase64(file) : null;
      const source = {
        ...(file && content ? { content_b64: content, filename: file.name } : { text }),
        labels: validLabels,
        backend,
        ...(backend !== "rules" ? { model } : {}),
      };
      if (mode === "classify") {
        setClassified(
          await classifyDocument({ ...source, multi_label: multiLabel, per_page: perPage }),
        );
      } else if (file && content) {
        const result = await splitDocument({ ...source, download: true });
        setSplit(result);
        // The render route clamps dpi to >= 72; past 40 pages the strip shows number tiles.
        const pages = Array.from({ length: Math.min(result.page_count, 40) }, (_, i) => i + 1);
        renderDocument(content, file.name, 72, pages)
          .then((r) => runId.current === thisRun && setThumbs(r.images))
          .catch(() => runId.current === thisRun && setThumbs(null));
      }
    } catch (err) {
      setError(
        toUserMessage(err, { unavailable: t("Classification isn't available on this server.") }),
      );
    } finally {
      setBusy(false);
    }
  }

  function updateLabel(index: number, patch: Partial<ClassLabel>) {
    setLabels((current) => current.map((l, i) => (i === index ? { ...l, ...patch } : l)));
  }

  if (presets.error) {
    return (
      <div>
        <PageHeader title="Classify & Split" subtitle={SUBTITLE} />
        <ComingSoon error={presets.error} />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <PageHeader
        title="Classify & Split"
        subtitle={SUBTITLE}
        actions={
          <Button onClick={run} disabled={!canRun} loading={busy}>
            {mode === "classify" ? "Classify" : "Split bundle"}
          </Button>
        }
      />

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Document" icon={<Upload className="h-4 w-4" />}>
          <div className="space-y-4">
            <Segmented
              value={mode}
              onChange={setMode}
              options={[
                { value: "classify", label: "Classify" },
                { value: "split", label: "Split a PDF bundle" },
              ]}
            />
            <Field
              label="File"
              hint={
                mode === "split"
                  ? "A PDF holding several documents."
                  : "PDF, image or text file. Pages without a text layer are OCR'd."
              }
            >
              <div className="flex items-center gap-2">
                <Button variant="secondary" size="sm" onClick={() => fileInput.current?.click()}>
                  Choose file
                </Button>
                <SamplePicker
                  use={mode === "split" ? "split" : "classify"}
                  align="left"
                  onSelect={setFile}
                />
                <span className="min-w-0 truncate text-xs text-muted-foreground">
                  {file ? file.name : t("No file selected")}
                </span>
                {file && (
                  <IconButton label="Remove file" className="h-8 w-8" onClick={() => setFile(null)}>
                    <Trash2 className="h-3.5 w-3.5" />
                  </IconButton>
                )}
                <input
                  ref={fileInput}
                  type="file"
                  accept={ACCEPT}
                  className="hidden"
                  data-testid="classify-file"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </div>
            </Field>
            {mode === "classify" && !file && (
              <Field label="Or paste text">
                <TextArea
                  rows={4}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder="FACTURE N° 2026-001 ..."
                />
              </Field>
            )}
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Classifier">
                <Select
                  aria-label="Classifier"
                  value={backend}
                  onChange={(e) => setBackend(e.target.value as ClassifierBackend)}
                >
                  <option value="rules">Keyword rules (no model)</option>
                  <option value="encoder">Zero-shot encoder</option>
                  <option value="chat">Language model</option>
                </Select>
              </Field>
              {backend !== "rules" && (
                <Field
                  label="Model"
                  hint={models.length === 0 ? "No live deployment of this kind." : undefined}
                >
                  <Select
                    aria-label="Model"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    disabled={models.length === 0}
                  >
                    {models.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </Select>
                </Field>
              )}
            </div>
            {mode === "classify" && (
              <div className="flex flex-wrap gap-4">
                <Checkbox
                  label="Several labels can apply"
                  checked={multiLabel}
                  onChange={(e) => setMultiLabel(e.target.checked)}
                />
                <Checkbox
                  label="Score each page"
                  checked={perPage}
                  onChange={(e) => setPerPage(e.target.checked)}
                />
              </div>
            )}
          </div>
        </Card>

        <Card
          title="Labels"
          subtitle="The document types to choose from. Descriptions guide the model backends."
          icon={<Tags className="h-4 w-4" />}
          actions={
            preset && (
              <Button variant="ghost" size="sm" onClick={() => setLabels(preset.labels)}>
                Reset to preset
              </Button>
            )
          }
        >
          <div className="space-y-2">
            {preset && (
              <p className="text-xs text-muted-foreground">
                {t("Preset")}: {t(preset.name)}
              </p>
            )}
            {labels.map((label, index) => (
              <div key={index} className="flex items-center gap-2">
                <TextInput
                  aria-label="Label name"
                  className="h-8 w-40 shrink-0"
                  value={label.name}
                  onChange={(e) => updateLabel(index, { name: e.target.value, keywords: [] })}
                />
                <TextInput
                  aria-label="Label description"
                  className="h-8"
                  placeholder="Description (optional)"
                  value={label.description ?? ""}
                  onChange={(e) => updateLabel(index, { description: e.target.value || null })}
                />
                <IconButton
                  label="Remove label"
                  className="h-8 w-8 shrink-0"
                  onClick={() => setLabels((c) => c.filter((_, i) => i !== index))}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </IconButton>
              </div>
            ))}
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setLabels((c) => [...c, { name: "", description: null }])}
            >
              <Plus className="h-3.5 w-3.5" />
              {t("Add label")}
            </Button>
          </div>
        </Card>
      </div>

      {error && <Alert tone="err">{error}</Alert>}

      {classified && <ClassifyResult result={classified} />}
      {split && <SplitResult result={split} thumbs={thumbs} />}
      {!classified && !split && !error && (
        <EmptyState
          icon={<FileStack className="h-5 w-5" />}
          title="No result yet"
          description="Pick a document and the labels, then classify it or split a bundle."
        />
      )}
    </div>
  );
}

function ScoreBar({ score }: { score: number }) {
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-32 overflow-hidden rounded-full bg-muted">
        <div className="h-full rounded-full bg-accent" style={{ width: pct(score) }} />
      </div>
      <span className="text-xs tabular-nums text-muted-foreground">{pct(score)}</span>
    </div>
  );
}

function Notes({ notes }: { notes: string[] }) {
  return (
    <>
      {notes.map((note) => (
        <Alert key={note} tone="warn">
          {note}
        </Alert>
      ))}
    </>
  );
}

function ClassifyResult({ result }: { result: ClassifyResponse }) {
  const { t } = useI18n();
  const columns: Column<LabelScore>[] = [
    { key: "label", header: "Label", render: (r) => t(r.label) },
    { key: "score", header: "Score", render: (r) => <ScoreBar score={r.score} /> },
  ];
  return (
    <Card
      title="Result"
      subtitle={t("{pages} page(s) · {backend} backend", {
        pages: result.page_count,
        backend: result.backend,
      })}
      actions={result.predicted.map((label) => (
        <Badge key={label} tone="info">
          {t(label)}
        </Badge>
      ))}
    >
      <div className="space-y-4">
        <Notes notes={result.notes} />
        <Table columns={columns} rows={result.labels} getRowKey={(r) => r.label} />
        {result.pages && (
          <div>
            <h3 className="mb-2 text-xs font-medium text-foreground">{t("Per page")}</h3>
            <div className="flex flex-wrap gap-2">
              {result.pages.map((p) => (
                <div key={p.page} className="rounded-md border border-border px-2.5 py-1.5 text-xs">
                  <span className="text-muted-foreground">{t("Page {n}", { n: p.page })}</span>{" "}
                  <span className="font-medium text-foreground">
                    {p.top ? t(p.top) : t("no text")}
                  </span>
                  {p.top && p.labels[0] && (
                    <span className="ml-1 text-muted-foreground">{pct(p.labels[0].score)}</span>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

function SplitResult({ result, thumbs }: { result: SplitResponse; thumbs: string[] | null }) {
  const { t } = useI18n();
  const toneOf = (page: number) => {
    const index = result.segments.findIndex((s) => page >= s.start_page && page <= s.end_page);
    return SEGMENT_TONES[Math.max(index, 0) % SEGMENT_TONES.length];
  };
  const columns: Column<SplitSegment>[] = [
    {
      key: "label",
      header: "Document",
      render: (s) => (
        <span className={cn("rounded border px-2 py-0.5 text-xs font-medium", toneOf(s.start_page))}>
          {t(s.label)}
        </span>
      ),
    },
    {
      key: "pages",
      header: "Pages",
      render: (s) =>
        s.start_page === s.end_page ? `${s.start_page}` : `${s.start_page}–${s.end_page}`,
    },
    { key: "confidence", header: "Confidence", render: (s) => <ScoreBar score={s.confidence} /> },
    {
      key: "why",
      header: "Why",
      render: (s) => <span className="text-xs text-muted-foreground">{s.reasons.join("; ")}</span>,
    },
    {
      key: "download",
      header: "",
      render: (s) => {
        const { content_b64: content, filename } = s;
        if (!content || !filename) return null;
        return (
          <Button variant="ghost" size="sm" onClick={() => downloadPdf(content, filename)}>
            <Download className="h-3.5 w-3.5" />
            {t("Download")}
          </Button>
        );
      },
    },
  ];
  return (
    <Card
      title="Split"
      subtitle={t("{docs} document(s) in {pages} page(s)", {
        docs: result.segments.length,
        pages: result.page_count,
      })}
    >
      <div className="space-y-4">
        <Notes notes={result.notes} />
        <div className="flex gap-2 overflow-x-auto pb-1" data-testid="page-strip">
          {result.pages.map((p) => (
            <div
              key={p.page}
              title={p.top ? t(p.top) : t("no text")}
              data-segment-tone={toneOf(p.page)}
              className={cn(
                "flex w-16 shrink-0 flex-col items-center rounded-md border-2 p-1",
                toneOf(p.page),
              )}
            >
              {thumbs?.[p.page - 1] ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={thumbs[p.page - 1]}
                  alt={t("Page {n}", { n: p.page })}
                  className="h-20 w-full rounded-sm bg-card object-contain"
                />
              ) : (
                <div className="grid h-20 w-full place-items-center rounded-sm bg-card text-sm font-medium">
                  {p.page}
                </div>
              )}
              <span className="mt-1 text-[10px] tabular-nums">{p.page}</span>
            </div>
          ))}
        </div>
        <Table columns={columns} rows={result.segments} getRowKey={(s) => `${s.start_page}`} />
      </div>
    </Card>
  );
}
