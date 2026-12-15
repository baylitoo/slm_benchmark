"use client";

import { useEffect, useMemo, useState } from "react";
import { Fingerprint, Search } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { StatRow, StatTile } from "../patterns/StatTile";
import { Table, type Column } from "../patterns/Table";
import {
  Alert,
  Badge,
  Button,
  Card,
  EmptyState,
  Field,
  Segmented,
  Select,
  TextArea,
  TextInput,
  type BadgeTone,
} from "../ui";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";
import { fileToBase64, ModelLoading } from "@/lib/api";
import {
  embedDocuments,
  listEmbedModels,
  similarity,
  type EmbedItem,
  type EmbedModality,
  type EmbedResult,
} from "@/lib/api/documents_embed";

const MODALITY_TONE: Record<EmbedModality, BadgeTone> = {
  text: "neutral",
  image: "info",
  document: "ok",
};

const MODALITY_LABEL: Record<EmbedModality, string> = {
  text: "Text",
  image: "Image",
  document: "Document pages",
};

const STRATEGY_LABEL: Record<EmbedResult["strategy"], string> = {
  texts: "Text lines",
  chunks: "Chunks",
  parse_chunk: "Parse + chunk",
  page_images: "Page images",
};

type InputKind = "text" | "file";
type FileMode = "auto" | "text" | "pages";
type Row = EmbedItem & { index: number; score: number | null };
type Translate = (message: string, variables?: Record<string, string | number>) => string;

function sourceLabel(item: EmbedItem, t: Translate): string {
  const parts: string[] = [];
  if (item.source.page != null) parts.push(t("Page {page}", { page: item.source.page }));
  if (item.source.chunk_id) parts.push(item.source.chunk_id);
  if (!parts.length) parts.push(t("Line"));
  return parts.join(" · ");
}

export function Embed({ active }: { active: boolean }) {
  const { t } = useI18n();
  const models = usePolling(listEmbedModels, 15_000, active);
  const [model, setModel] = useState("");
  const [inputKind, setInputKind] = useState<InputKind>("text");
  const [lines, setLines] = useState("");
  const [file, setFile] = useState<File | null>(null);
  // The native file input cannot show a file set from code.
  const [sampleName, setSampleName] = useState<string | null>(null);
  const [fileMode, setFileMode] = useState<FileMode>("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<EmbedResult | null>(null);
  const [query, setQuery] = useState("");
  const [probing, setProbing] = useState(false);
  const [scored, setScored] = useState<{ result: EmbedResult; values: (number | null)[] } | null>(null);
  const scores = scored && scored.result === result ? scored.values : null;

  const available = useMemo(() => models.data ?? [], [models.data]);
  useEffect(() => {
    if (!available.length) return;
    if (!available.some((m) => m.name === model)) setModel(available[0].name);
  }, [available, model]);
  const selected = available.find((m) => m.name === model);
  useEffect(() => {
    if (selected?.modality === "text" && fileMode === "pages") setFileMode("auto");
  }, [selected, fileMode]);

  function report(e: unknown) {
    if (e instanceof ModelLoading) setNotice(e.message);
    else setError(e instanceof Error ? e.message : t("Embedding request failed."));
  }

  async function run() {
    setError(null);
    setNotice(null);
    setScored(null);
    setBusy(true);
    try {
      if (inputKind === "text") {
        const texts = lines.split("\n").map((l) => l.trim()).filter(Boolean);
        if (!texts.length) throw new Error(t("Enter at least one line of text."));
        setResult(await embedDocuments({ model, texts }));
      } else {
        if (!file) throw new Error(t("Choose a PDF or image first."));
        const content_b64 = await fileToBase64(file);
        setResult(
          await embedDocuments({ model, mode: fileMode, file: { filename: file.name, content_b64 } }),
        );
      }
    } catch (e) {
      report(e);
    } finally {
      setBusy(false);
    }
  }

  async function probe() {
    if (!result || !query.trim()) return;
    setError(null);
    setNotice(null);
    setProbing(true);
    try {
      const res = await embedDocuments({ model: result.model, texts: [query.trim()] });
      const q = res.items[0];
      setScored({ result, values: result.items.map((item) => (q ? similarity(q, item) : null)) });
    } catch (e) {
      report(e);
    } finally {
      setProbing(false);
    }
  }

  const rows: Row[] = useMemo(() => {
    if (!result) return [];
    const base = result.items.map((item, index) => ({ ...item, index, score: scores?.[index] ?? null }));
    if (!scores) return base;
    return [...base].sort((a, b) => (b.score ?? -Infinity) - (a.score ?? -Infinity));
  }, [result, scores]);

  const columns: Column<Row>[] = [
    { key: "index", header: "#", render: (r) => r.index + 1, className: "w-12 tabular-nums" },
    {
      key: "source",
      header: "Source",
      render: (r) => sourceLabel(r, t),
      className: "whitespace-nowrap",
    },
    {
      key: "content",
      header: "Content",
      render: (r) => (
        <span className="line-clamp-2 text-xs text-muted-foreground">
          {r.text ?? t("Page image")}
        </span>
      ),
    },
    {
      key: "shape",
      header: "Shape",
      render: (r) => (
        <span className="font-mono text-xs">
          {r.multi_vector_shape ? r.multi_vector_shape.join(" × ") : (r.vector?.length ?? result?.dimensions)}
        </span>
      ),
    },
    {
      key: "norm",
      header: "Norm",
      render: (r) => <span className="font-mono text-xs">{r.norm.toFixed(3)}</span>,
      sortAccessor: (r) => r.norm,
    },
  ];
  if (scores) {
    columns.push({
      key: "score",
      header: "Similarity",
      render: (r) =>
        r.score == null ? "—" : <span className="font-mono text-xs">{r.score.toFixed(4)}</span>,
      sortAccessor: (r) => r.score,
    });
  }

  const noModels = !models.loading && !models.error && available.length === 0;

  return (
    <div className="space-y-4">
      <PageHeader
        title="Embed"
        subtitle="Vectorize documents: text chunks, page images or whole PDFs."
        actions={
          <SamplePicker
            use="search"
            onSelect={(picked) => {
              setFile(picked);
              setInputKind("file");
              setSampleName(picked.name);
            }}
          />
        }
      />

      {models.error != null && !models.data ? (
        <Alert>{t("Couldn't load embedding models.")}</Alert>
      ) : null}

      {noModels ? (
        <EmptyState
          icon={<Fingerprint className="h-5 w-5" />}
          title="No embedding model deployed"
          description="Deploy a text embedding model (family 'embedding' or 'embeddinggemma2') or an image/document embedder, then come back."
        />
      ) : (
        <Card title="Input" subtitle="Pick a model, then embed text lines or a document.">
          <div className="grid gap-4 md:grid-cols-2">
            <Field label="Model" htmlFor="embed-model">
              <Select
                id="embed-model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={!available.length}
              >
                {available.map((m) => (
                  <option key={m.name} value={m.name}>
                    {`${m.name} · ${t(MODALITY_LABEL[m.modality])}${m.ready ? "" : ` · ${t("not ready")}`}`}
                  </option>
                ))}
              </Select>
            </Field>
            <div className="flex items-end gap-2 pb-2">
              {selected && (
                <Badge tone={MODALITY_TONE[selected.modality]}>{MODALITY_LABEL[selected.modality]}</Badge>
              )}
              {selected?.family && <Badge>{selected.family}</Badge>}
            </div>
          </div>

          <div className="mt-4">
            <Segmented
              value={inputKind}
              onChange={setInputKind}
              options={[
                { value: "text", label: "Text lines" },
                { value: "file", label: "Document" },
              ]}
            />
          </div>

          <div className="mt-4">
            {inputKind === "text" ? (
              <Field label="Texts" hint="One item per line." htmlFor="embed-lines">
                <TextArea
                  id="embed-lines"
                  rows={6}
                  value={lines}
                  onChange={(e) => setLines(e.target.value)}
                  placeholder="Invoice INV-2041, total 5 400 EUR"
                />
              </Field>
            ) : (
              <div className="grid gap-4 md:grid-cols-2">
                <Field
                  label="File"
                  hint="PDF or image. Image and document models embed each page; text models parse and chunk it first."
                  htmlFor="embed-file"
                >
                  <input
                    id="embed-file"
                    type="file"
                    accept=".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff,.txt,.md"
                    onChange={(e) => {
                      setFile(e.target.files?.[0] ?? null);
                      setSampleName(null);
                    }}
                    className="block w-full text-sm text-foreground file:mr-3 file:rounded-md file:border file:border-border file:bg-card file:px-3 file:py-1.5 file:text-xs file:text-foreground"
                  />
                  {sampleName && (
                    <p className="mt-1 text-xs text-muted-foreground">
                      {t("Sample loaded: {name}", { name: sampleName })}
                    </p>
                  )}
                </Field>
                <Field label="Strategy" htmlFor="embed-mode">
                  <Select
                    id="embed-mode"
                    value={fileMode}
                    onChange={(e) => setFileMode(e.target.value as FileMode)}
                  >
                    <option value="auto">Auto (by model modality)</option>
                    <option value="text">Parse + chunk + text embeddings</option>
                    <option value="pages" disabled={selected?.modality === "text"}>
                      Page images
                    </option>
                  </Select>
                </Field>
              </div>
            )}
          </div>

          <div className="mt-4">
            <Button type="button" loading={busy} disabled={!model} onClick={() => void run()}>
              <Fingerprint className="h-4 w-4" />
              {t("Compute embeddings")}
            </Button>
          </div>
        </Card>
      )}

      {notice && <Alert tone="info">{notice}</Alert>}
      {error && <Alert>{error}</Alert>}

      {result?.truncated && (
        <Alert tone="warn">
          {t("Only the first {shown} of {total} pages were embedded. Raise max pages or split the document.", {
            shown: result.items.length,
            total: result.pages_total ?? result.items.length,
          })}
        </Alert>
      )}

      {result && (
        <>
          <StatRow className="lg:grid-cols-4">
            <StatTile label="Dimensions" value={result.dimensions} />
            <StatTile label="Items" value={result.items.length} />
            <StatTile
              label="Strategy"
              value={t(STRATEGY_LABEL[result.strategy])}
              detail={t(MODALITY_LABEL[result.modality])}
            />
            <StatTile label="Latency" value={`${result.latency_ms} ms`} />
          </StatRow>

          <Card
            title="Similarity probe"
            subtitle="Embed a query with the same model and rank the items by similarity."
          >
            <form
              className="flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                void probe();
              }}
            >
              <TextInput
                aria-label="Query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="What is the invoice total?"
              />
              <Button type="submit" variant="secondary" loading={probing} disabled={!query.trim()}>
                <Search className="h-4 w-4" />
                {t("Rank")}
              </Button>
            </form>
          </Card>

          <Table columns={columns} rows={rows} getRowKey={(r) => r.id} emptyLabel="Nothing was embedded" />
        </>
      )}
    </div>
  );
}
