"use client";

import { useEffect, useRef, useState } from "react";
import { FileCode2, FileDown, FileUp, Sparkles } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { Alert, Badge, Button, Card, Field, Select } from "../ui";
import { Findings } from "./einvoice/Findings";
import { InvoiceSummary, LinesTable, VatTable } from "./einvoice/InvoiceView";
import { getDeployments, isLiveDeployment, type DeploymentRecord } from "@/lib/api";
import {
  extractEInvoice,
  generateEInvoice,
  parseEInvoice,
  type EInvoice as EInvoiceModel,
  type EInvoiceFormat,
  type EInvoiceProfile,
  type EInvoiceValidation,
} from "@/lib/api/documents_einvoice";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/cn";

const FORMAT_LABEL: Record<EInvoiceFormat, string> = {
  "factur-x": "Factur-X (PDF + CII)",
  cii: "UN/CEFACT CII",
  ubl: "UBL 2.1",
  pdf: "Plain PDF",
};

interface Loaded {
  file: File;
  format: EInvoiceFormat;
  profile: EInvoiceProfile | null;
  attachment: string | null;
  source: "file" | "extraction";
  invoice: EInvoiceModel | null;
  validation: EInvoiceValidation | null;
  notes: string[];
}

function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const isInvoiceSample = (sample: { document_type: string }) => sample.document_type === "invoice";

export function EInvoice({ active }: { active: boolean }) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState<"parse" | "extract" | "xml" | "pdf" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [deployments, setDeployments] = useState<DeploymentRecord[] | null>(null);
  const [deployment, setDeployment] = useState("");

  const needsExtraction = loaded?.format === "pdf" && !loaded.invoice;

  useEffect(() => {
    if (!active || !needsExtraction || deployments) return;
    getDeployments()
      .then((all) => {
        const live = all.filter(isLiveDeployment);
        setDeployments(live);
        if (live[0]?.spec?.name) setDeployment(live[0].spec.name);
      })
      .catch(() => setDeployments([]));
  }, [active, needsExtraction, deployments]);

  async function open(file: File) {
    setBusy("parse");
    setError(null);
    try {
      const r = await parseEInvoice(file);
      setLoaded({
        file,
        format: r.format,
        profile: r.profile,
        attachment: r.attachment_name,
        source: "file",
        invoice: r.invoice,
        validation: r.validation,
        notes: r.notes,
      });
    } catch (e) {
      setLoaded(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function extract() {
    if (!loaded) return;
    setBusy("extract");
    setError(null);
    try {
      const r = await extractEInvoice(loaded.file, { deployment: deployment || undefined });
      setLoaded({
        ...loaded,
        source: r.source === "extraction" ? "extraction" : "file",
        profile: r.validation.profile,
        invoice: r.invoice,
        validation: r.validation,
        notes: [
          ...r.notes,
          ...(r.model_profile ? [t("Extracted by {model}", { model: r.model_profile })] : []),
        ],
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function exportAs(output: "xml" | "pdf") {
    if (!loaded?.invoice) return;
    setBusy(output);
    setError(null);
    try {
      const { blob, filename } = await generateEInvoice(loaded.invoice, output);
      download(blob, filename);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <div>
      <PageHeader
        title="E-invoicing"
        subtitle="Read, validate and produce Factur-X, UBL and CII invoices for the French e-invoicing reform."
        actions={
          <>
            <SamplePicker use="extract" filter={isInvoiceSample} onSelect={open} />
            {loaded?.invoice ? (
              <>
                <Button
                  variant="secondary"
                  size="sm"
                  loading={busy === "pdf"}
                  onClick={() => exportAs("pdf")}
                  title="PDF with factur-x.xml attached (Factur-X structure, not a validated PDF/A-3)"
                >
                  <FileDown className="h-4 w-4" />
                  {t("Factur-X PDF")}
                </Button>
                <Button size="sm" loading={busy === "xml"} onClick={() => exportAs("xml")}>
                  <FileCode2 className="h-4 w-4" />
                  {t("Export CII XML")}
                </Button>
              </>
            ) : null}
          </>
        }
      />

      <div className="space-y-5">
        <button
          type="button"
          onClick={() => input.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file) void open(file);
          }}
          className={cn(
            "flex w-full flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition",
            dragging ? "border-accent bg-accent/5" : "border-border bg-card hover:bg-muted/40",
          )}
        >
          <FileUp className="mb-2 h-6 w-6 text-muted-foreground" />
          <span className="text-sm font-medium text-foreground">
            {busy === "parse"
              ? t("Reading…")
              : loaded
                ? loaded.file.name
                : t("Drop an invoice: Factur-X PDF, CII or UBL XML, or a plain PDF")}
          </span>
          <span className="mt-1 text-xs text-muted-foreground">
            {t("Format and profile are detected automatically.")}
          </span>
        </button>
        <input
          ref={input}
          type="file"
          accept=".pdf,.xml,application/pdf,application/xml,text/xml"
          className="hidden"
          data-testid="einvoice-file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void open(file);
            e.target.value = "";
          }}
        />

        {error && <Alert>{error}</Alert>}

        {loaded && (
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="text-muted-foreground">{t("Detected")}</span>
            <Badge tone="info">{t(FORMAT_LABEL[loaded.format])}</Badge>
            {loaded.profile && <Badge>{t("Profile {p}", { p: loaded.profile })}</Badge>}
            {loaded.attachment && (
              <Badge>
                <span className="font-mono">{loaded.attachment}</span>
              </Badge>
            )}
            {loaded.source === "extraction" && <Badge tone="warn">{t("Model-extracted")}</Badge>}
          </div>
        )}
        {loaded?.notes.map((note) => (
          <Alert key={note} tone="info">
            {note}
          </Alert>
        ))}

        {needsExtraction && (
          <Card
            title="Extract with a model"
            subtitle="This PDF has no embedded invoice XML. A deployed extraction model reads it into the EN 16931 model, then it is validated."
            icon={<Sparkles className="h-4 w-4" />}
          >
            <div className="flex flex-wrap items-end gap-3">
              <Field label="Deployment" className="w-72">
                <Select
                  value={deployment}
                  onChange={(e) => setDeployment(e.target.value)}
                  disabled={!deployments?.length}
                >
                  {!deployments?.length && <option value="">{t("Default extraction profile")}</option>}
                  {deployments?.map((d) => {
                    const name = d.spec?.name ?? "";
                    return (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    );
                  })}
                </Select>
              </Field>
              <Button loading={busy === "extract"} onClick={extract}>
                {t("Extract invoice")}
              </Button>
            </div>
          </Card>
        )}

        {loaded?.invoice && (
          <>
            <InvoiceSummary invoice={loaded.invoice} />
            {loaded.validation && <Findings validation={loaded.validation} />}
            <Card title="Lines">
              <LinesTable invoice={loaded.invoice} />
            </Card>
            <Card title="VAT breakdown">
              <VatTable invoice={loaded.invoice} />
            </Card>
          </>
        )}
      </div>
    </div>
  );
}
