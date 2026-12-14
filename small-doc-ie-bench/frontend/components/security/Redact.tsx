"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, FileLock2, ScanSearch } from "lucide-react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { fileToBase64, renderDocument } from "@/lib/api";
import {
  applyRedaction,
  pdfObjectUrl,
  previewRedaction,
  type RedactAnalyzer,
  type RedactPreview,
  type RedactedPdf,
  type RedactionBox,
} from "@/lib/api/security_redact";
import { Alert, Badge, Button, Card, Checkbox, EmptyState, Field, TextArea, TextInput } from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { Table, type Column } from "../patterns/Table";

const PATTERN_TYPES = ["EMAIL", "PHONE", "IBAN", "CREDIT_CARD", "NATIONAL_ID", "IP_ADDRESS"];
const MODEL_TYPES = ["PERSON", "ADDRESS", "ORGANIZATION", "DATE_OF_BIRTH"];
const PREVIEW_DPI = 100;
const MAX_RENDERED_PAGES = 20;

const SOURCE_LABELS: Record<RedactionBox["source"], string> = {
  regex: "Pattern",
  model: "PII model",
  term: "Extra term",
  manual: "Manual",
};

function Chip({ label, on, onToggle }: { label: string; on: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onToggle}
      className={cn(
        "rounded-full border px-2.5 py-0.5 font-mono text-xs transition",
        on
          ? "border-accent bg-accent/10 text-foreground"
          : "border-border text-muted-foreground hover:text-foreground",
      )}
    >
      {label}
    </button>
  );
}

function PageOverlay({
  page,
  image,
  excluded,
  onToggle,
}: {
  page: RedactPreview["pages"][number];
  image: string;
  excluded: Set<string>;
  onToggle: (id: string) => void;
}) {
  const { t } = useI18n();
  return (
    <div className="relative w-full overflow-hidden rounded-md border border-border bg-card">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={image} alt={t("Page {n}", { n: page.page })} className="block w-full" />
      {page.boxes.map((box) => {
        const off = excluded.has(box.id);
        return (
          <button
            key={box.id}
            type="button"
            title={`${box.type} · ${off ? t("kept visible") : t("will be redacted")}`}
            aria-label={`${box.type} ${box.id}`}
            aria-pressed={!off}
            onClick={() => onToggle(box.id)}
            className={cn(
              "absolute rounded-[2px] transition",
              off
                ? "border border-dashed border-rose-500 bg-transparent"
                : "bg-black/85 ring-1 ring-black hover:bg-black/60",
            )}
            style={{
              left: `${(box.bbox.x0 / page.width) * 100}%`,
              top: `${(box.bbox.y0 / page.height) * 100}%`,
              width: `${((box.bbox.x1 - box.bbox.x0) / page.width) * 100}%`,
              height: `${((box.bbox.y1 - box.bbox.y0) / page.height) * 100}%`,
            }}
          />
        );
      })}
    </div>
  );
}

const isPdfSample = (sample: { kind: string }) => sample.kind === "pdf";

export function Redact({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const [file, setFile] = useState<File | null>(null);
  // The native file input cannot show a file set from code.
  const [sampleName, setSampleName] = useState<string | null>(null);
  const fileRef = useRef<File | null>(null);
  const [types, setTypes] = useState<Set<string>>(new Set(PATTERN_TYPES));
  const [useModel, setUseModel] = useState(false);
  const [guardModel, setGuardModel] = useState("gliner-multi-pii");
  const [terms, setTerms] = useState("");
  const [preview, setPreview] = useState<RedactPreview | null>(null);
  const [images, setImages] = useState<Record<number, string>>({});
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<RedactedPdf | null>(null);
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState<"detect" | "apply" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    };
  }, [downloadUrl]);

  const allBoxes = useMemo(() => preview?.pages.flatMap((p) => p.boxes) ?? [], [preview]);
  const kept = allBoxes.filter((b) => !excluded.has(b.id));

  function toggleIn(setter: typeof setTypes, value: string) {
    setter((prev) => {
      const next = new Set(prev);
      if (next.has(value)) next.delete(value);
      else next.add(value);
      return next;
    });
  }

  function clearResult() {
    setResult(null);
    setDownloadUrl(null);
  }

  function toggleBox(id: string) {
    toggleIn(setExcluded, id);
    clearResult();
  }

  function pickFile(next: File | null) {
    fileRef.current = next;
    setFile(next);
    setPreview(null);
    setImages({});
    setExcluded(new Set());
    clearResult();
    setError(null);
  }

  async function detect() {
    if (!file) return;
    setBusy("detect");
    setError(null);
    clearResult();
    try {
      const b64 = await fileToBase64(file);
      const analyzers: RedactAnalyzer[] = useModel ? ["regex", "model"] : ["regex"];
      const res = await previewRedaction(b64, file.name, {
        entityTypes: [...types].filter((ty) => useModel || PATTERN_TYPES.includes(ty)),
        analyzers,
        guardModel: useModel ? guardModel.trim() : undefined,
        terms: terms
          .split("\n")
          .map((s) => s.trim())
          .filter(Boolean),
      });
      if (fileRef.current !== file) return;
      setPreview(res);
      setExcluded(new Set());
      const pages = res.pages.map((p) => p.page).slice(0, MAX_RENDERED_PAGES);
      try {
        const rendered = await renderDocument(b64, file.name, PREVIEW_DPI, pages);
        if (fileRef.current !== file) return;
        setImages(Object.fromEntries(pages.map((n, i) => [n, rendered.images[i]])));
      } catch {
        setImages({}); // no page images: the region table still drives the review
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function apply() {
    if (!file || !preview) return;
    setBusy("apply");
    setError(null);
    try {
      const b64 = await fileToBase64(file);
      const res = await applyRedaction(b64, file.name, kept);
      if (fileRef.current !== file) return;
      setResult(res);
      setDownloadUrl(pdfObjectUrl(res.pdf_b64));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const columns: Column<RedactionBox>[] = [
    {
      key: "keep",
      header: "Redact",
      render: (b) => (
        <Checkbox
          label=""
          aria-label={t("Redact {id}", { id: b.id })}
          checked={!excluded.has(b.id)}
          onChange={() => toggleBox(b.id)}
        />
      ),
    },
    { key: "page", header: "Page", render: (b) => b.page, sortAccessor: (b) => b.page },
    {
      key: "type",
      header: "Type",
      render: (b) => <Badge>{b.type}</Badge>,
      sortAccessor: (b) => b.type,
    },
    { key: "source", header: "Found by", render: (b) => t(SOURCE_LABELS[b.source]) },
    {
      key: "bbox",
      header: "Position (pt)",
      render: (b) => (
        <span className="font-mono text-xs text-muted-foreground">
          {Math.round(b.bbox.x0)}, {Math.round(b.bbox.y0)} → {Math.round(b.bbox.x1)},{" "}
          {Math.round(b.bbox.y1)}
        </span>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="PDF redaction"
        subtitle="Black out personal data directly on the PDF, page by page."
        actions={
          <SamplePicker
            use="redact"
            filter={isPdfSample}
            onSelect={(sample) => {
              pickFile(sample);
              setSampleName(sample.name);
            }}
          />
        }
      />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,340px)_minmax(0,1fr)]">
        <Card title="Document" icon={<FileLock2 className="h-4 w-4" />}>
          <div className="space-y-4">
            <Field label="PDF file" htmlFor="redact-file">
              <input
                id="redact-file"
                type="file"
                accept="application/pdf,.pdf"
                onChange={(e) => {
                  pickFile(e.target.files?.[0] ?? null);
                  setSampleName(null);
                }}
                className="block w-full text-sm text-foreground file:mr-3 file:rounded-md file:border file:border-border file:bg-card file:px-3 file:py-1.5 file:text-sm file:text-foreground"
              />
              {sampleName && (
                <p className="mt-1 text-xs text-muted-foreground">
                  {t("Sample loaded: {name}", { name: sampleName })}
                </p>
              )}
            </Field>
            <Field label="Personal data to redact">
              <div className="flex flex-wrap gap-1.5">
                {(useModel ? [...PATTERN_TYPES, ...MODEL_TYPES] : PATTERN_TYPES).map((ty) => (
                  <Chip
                    key={ty}
                    label={ty}
                    on={types.has(ty)}
                    onToggle={() => toggleIn(setTypes, ty)}
                  />
                ))}
              </div>
            </Field>
            <Checkbox
              label="Also detect with a PII model"
              hint="Finds names, addresses and organizations the pattern rules miss."
              checked={useModel}
              onChange={(e) => {
                setUseModel(e.target.checked);
                if (e.target.checked) setTypes((prev) => new Set([...prev, ...MODEL_TYPES]));
              }}
            />
            {useModel && (
              <Field label="PII model" hint="Deployment or profile name of the encoder.">
                <TextInput value={guardModel} onChange={(e) => setGuardModel(e.target.value)} />
              </Field>
            )}
            <Field label="Extra terms" hint="One per line; matched as whole words, any case.">
              <TextArea
                rows={3}
                value={terms}
                onChange={(e) => setTerms(e.target.value)}
                placeholder="Project Falcon"
              />
            </Field>
            <Button
              onClick={detect}
              disabled={!file || busy !== null}
              loading={busy === "detect"}
              className="w-full"
            >
              <ScanSearch className="h-4 w-4" />
              {t("Detect personal data")}
            </Button>
          </div>
        </Card>

        <div className="min-w-0 space-y-4">
          {error && <Alert>{error}</Alert>}
          {!preview ? (
            <EmptyState
              title="No document analyzed yet"
              description="Upload a PDF and run detection to review the regions before redacting."
            />
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-sm text-muted-foreground">
                  {t("{kept} of {total} regions selected on {pages} pages", {
                    kept: kept.length,
                    total: allBoxes.length,
                    pages: preview.pages.length,
                  })}
                </p>
                <div className="flex items-center gap-2">
                  {result && downloadUrl && (
                    <a
                      href={downloadUrl}
                      download={result.filename}
                      className="inline-flex h-9 items-center gap-2 rounded-md border border-border bg-card px-3 text-sm font-medium text-foreground hover:bg-muted"
                    >
                      <Download className="h-4 w-4" />
                      {t("Download redacted PDF")}
                    </a>
                  )}
                  <Button
                    onClick={apply}
                    disabled={busy !== null || kept.length === 0}
                    loading={busy === "apply"}
                  >
                    {t("Redact {n} regions", { n: kept.length })}
                  </Button>
                </div>
              </div>
              {preview.burn_method === "rasterize" && (
                <Alert tone="warn">
                  {t(
                    "Pages will be rasterized: the redacted PDF keeps no selectable text. Install PyMuPDF on the server to keep the text layer.",
                  )}
                </Alert>
              )}
              {preview.unread_pages.length > 0 && (
                <Alert tone="warn">
                  {t(
                    "Text on page(s) {pages} could not be located precisely (rotated or scanned). Check those pages and add extra terms if something is missed.",
                    { pages: preview.unread_pages.join(", ") },
                  )}
                </Alert>
              )}
              {result && (
                <Alert tone="info">
                  {t("Redacted {n} regions; no text remains under the boxes.", {
                    n: result.report.total,
                  })}
                </Alert>
              )}
              {preview.pages.some((p) => images[p.page]) && (
                <div className="grid gap-4 xl:grid-cols-2">
                  {preview.pages
                    .filter((p) => images[p.page])
                    .map((p) => (
                      <div key={p.page}>
                        <p className="mb-1 text-xs text-muted-foreground">
                          {t("Page {n}", { n: p.page })} · {t("click a box to keep it visible")}
                        </p>
                        <PageOverlay
                          page={p}
                          image={images[p.page]}
                          excluded={excluded}
                          onToggle={toggleBox}
                        />
                      </div>
                    ))}
                </div>
              )}
              <Card title="Regions" bodyClassName="p-0">
                <Table
                  columns={columns}
                  rows={allBoxes}
                  getRowKey={(b) => b.id}
                  emptyLabel="No personal data found"
                  emptyDescription="Try more types, the PII model, or extra terms."
                />
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
