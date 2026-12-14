"use client";

import { useRef, useState } from "react";
import { FileText, Trash2, Upload } from "lucide-react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Alert, Button, Checkbox, Dialog, Field, Segmented, Select, TextArea, TextInput } from "../../ui";
import {
  startBatchJob,
  type BatchJob,
  type BatchOperation,
  type BatchOperationId,
} from "@/lib/api/documents_batch";
import { OPERATION_FIELDS, initialValues, missingRequired, toParams, type ParamValues } from "./params";

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.tif,.tiff,.txt";
const STEPS = ["Files", "Operation", "Settings"] as const;

type Source = "upload" | "bucket";

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function NewJobDialog({
  open,
  onClose,
  operations,
  onStarted,
}: {
  open: boolean;
  onClose: () => void;
  operations: BatchOperation[];
  onStarted: (job: BatchJob) => void;
}) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [step, setStep] = useState(0);
  const [source, setSource] = useState<Source>("upload");
  const [files, setFiles] = useState<File[]>([]);
  const [sourceUri, setSourceUri] = useState("");
  const [dragging, setDragging] = useState(false);
  const [operation, setOperation] = useState<BatchOperationId | null>(null);
  const [values, setValues] = useState<ParamValues>({});
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  function reset() {
    setStep(0);
    setFiles([]);
    setSourceUri("");
    setOperation(null);
    setValues({});
    setName("");
    setError(null);
  }

  function close() {
    reset();
    onClose();
  }

  function addFiles(list: FileList | null) {
    if (!list) return;
    const incoming = Array.from(list);
    setFiles((current) => {
      const seen = new Set(current.map((f) => `${f.name}:${f.size}`));
      return [...current, ...incoming.filter((f) => !seen.has(`${f.name}:${f.size}`))];
    });
  }

  function pick(op: BatchOperationId) {
    setOperation(op);
    setValues(initialValues(op));
    setError(null);
  }

  const chosen = operations.find((o) => o.id === operation) ?? null;
  const nonPdf = chosen?.pdf_only ? files.filter((f) => !f.name.toLowerCase().endsWith(".pdf")) : [];
  const hasInput = source === "upload" ? files.length > 0 : sourceUri.trim().startsWith("s3://");
  const canNext = step === 0 ? hasInput : step === 1 ? Boolean(chosen?.available) && !nonPdf.length : true;

  async function start() {
    if (!operation) return;
    const missing = missingRequired(operation, values);
    if (missing) {
      setError(t("{field} is required", { field: t(missing) }));
      return;
    }
    let params: Record<string, unknown>;
    try {
      params = toParams(operation, values);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    setStarting(true);
    setError(null);
    try {
      const started = await startBatchJob({
        operation,
        params,
        name,
        files: source === "upload" ? files : undefined,
        sourceUri: source === "bucket" ? sourceUri : undefined,
      });
      onStarted(started.job);
      close();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  }

  const footer = (
    <div className="flex w-full items-center justify-between gap-2">
      <span className="text-xs text-muted-foreground">
        {t("Step {n} of {total}", { n: step + 1, total: STEPS.length })}
      </span>
      <div className="flex gap-2">
        {step > 0 && (
          <Button variant="secondary" onClick={() => setStep(step - 1)} disabled={starting}>
            {t("Back")}
          </Button>
        )}
        {step < STEPS.length - 1 ? (
          <Button onClick={() => setStep(step + 1)} disabled={!canNext}>
            {t("Next")}
          </Button>
        ) : (
          <Button onClick={start} loading={starting}>
            {t("Start batch")}
          </Button>
        )}
      </div>
    </div>
  );

  return (
    <Dialog
      open={open}
      onClose={close}
      title="New batch"
      subtitle="Run many documents through one operation."
      footer={footer}
      className="max-w-2xl"
    >
      <ol className="mb-4 flex gap-2 text-xs">
        {STEPS.map((label, i) => (
          <li
            key={label}
            className={cn(
              "flex items-center gap-1.5 rounded-full border px-2.5 py-1",
              i === step
                ? "border-accent/40 bg-accent/10 text-foreground"
                : "border-border text-muted-foreground",
            )}
          >
            <span className="tabular-nums">{i + 1}</span> {t(label)}
          </li>
        ))}
      </ol>

      {step === 0 && (
        <div className="space-y-3">
          <Segmented
            value={source}
            onChange={setSource}
            options={[
              { value: "upload", label: t("Upload files") },
              { value: "bucket", label: t("Bucket prefix") },
            ]}
          />
          {source === "upload" ? (
            <>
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
                  addFiles(e.dataTransfer.files);
                }}
                className={cn(
                  "flex w-full flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-6 py-8 text-sm transition",
                  dragging ? "border-accent bg-accent/10" : "border-border bg-muted/20 hover:bg-muted/40",
                )}
              >
                <Upload className="h-5 w-5 text-muted-foreground" />
                <span className="font-medium text-foreground">{t("Drop files here or browse")}</span>
                <span className="text-xs text-muted-foreground">
                  {t("PDF, PNG, JPEG, TIFF or plain text. Up to 500 files.")}
                </span>
              </button>
              <input
                ref={input}
                type="file"
                multiple
                accept={ACCEPT}
                className="hidden"
                aria-label={t("Documents")}
                onChange={(e) => {
                  addFiles(e.target.files);
                  e.target.value = "";
                }}
              />
              {files.length > 0 && (
                <ul className="scroll-thin max-h-48 divide-y divide-border/60 overflow-y-auto rounded-md border border-border">
                  {files.map((file, i) => (
                    <li key={`${file.name}:${file.size}`} className="flex items-center gap-2 px-3 py-1.5 text-sm">
                      <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
                      <span className="min-w-0 flex-1 truncate">{file.name}</span>
                      <span className="text-xs tabular-nums text-muted-foreground">{formatSize(file.size)}</span>
                      <button
                        type="button"
                        aria-label={t("Remove {name}", { name: file.name })}
                        onClick={() => setFiles(files.filter((_, j) => j !== i))}
                        className="text-muted-foreground hover:text-foreground"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <Field
              label="Bucket prefix"
              hint="An S3-compatible prefix the platform is allowed to read, e.g. s3://intake/2026-03/"
            >
              <TextInput
                value={sourceUri}
                placeholder="s3://bucket/prefix/"
                onChange={(e) => setSourceUri(e.target.value)}
              />
            </Field>
          )}
        </div>
      )}

      {step === 1 && (
        <div className="space-y-3">
          <div className="grid gap-2 sm:grid-cols-2">
            {operations.map((op) => (
              <button
                key={op.id}
                type="button"
                disabled={!op.available}
                onClick={() => pick(op.id)}
                className={cn(
                  "rounded-lg border px-3 py-2.5 text-left text-sm transition disabled:cursor-not-allowed disabled:opacity-50",
                  operation === op.id
                    ? "border-accent bg-accent/10"
                    : "border-border bg-card hover:bg-muted/40",
                )}
              >
                <span className="block font-medium text-foreground">{t(op.label)}</span>
                <span className="block text-xs text-muted-foreground">
                  {op.available ? (op.pdf_only ? t("PDF files only") : t("Any supported file")) : t("Not available on this platform")}
                </span>
              </button>
            ))}
          </div>
          {nonPdf.length > 0 && (
            <Alert tone="warn">
              {t("{count} files are not PDFs; remove them or pick another operation.", { count: nonPdf.length })}
            </Alert>
          )}
        </div>
      )}

      {step === 2 && operation && (
        <div className="space-y-3">
          <Field label="Job name">
            <TextInput
              value={name}
              placeholder={t("e.g. March supplier invoices")}
              onChange={(e) => setName(e.target.value)}
            />
          </Field>
          <div className="grid gap-3 sm:grid-cols-2">
            {OPERATION_FIELDS[operation].map((field) => {
              const value = values[field.key];
              const set = (next: string | boolean) => setValues({ ...values, [field.key]: next });
              if (field.kind === "checkbox") {
                return (
                  <Checkbox
                    key={field.key}
                    label={field.label}
                    checked={Boolean(value)}
                    onChange={(e) => set(e.target.checked)}
                    className="sm:col-span-2"
                  />
                );
              }
              return (
                <Field
                  key={field.key}
                  label={field.label}
                  hint={field.hint}
                  required={field.required}
                  className={field.kind === "json" ? "sm:col-span-2" : undefined}
                >
                  {field.kind === "select" ? (
                    <Select aria-label={t(field.label)} value={String(value ?? "")} onChange={(e) => set(e.target.value)}>
                      {field.options?.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </Select>
                  ) : field.kind === "json" ? (
                    <TextArea
                      aria-label={t(field.label)}
                      rows={4}
                      className="font-mono text-xs"
                      value={String(value ?? "")}
                      onChange={(e) => set(e.target.value)}
                    />
                  ) : (
                    <TextInput
                      aria-label={t(field.label)}
                      value={String(value ?? "")}
                      placeholder={field.placeholder}
                      onChange={(e) => set(e.target.value)}
                    />
                  )}
                </Field>
              );
            })}
          </div>
          {error && <Alert>{error}</Alert>}
        </div>
      )}
    </Dialog>
  );
}
