"use client";

import { useRef, useState } from "react";
import { Check, Copy, Download, FileText, X } from "lucide-react";
import { Alert, Badge, Button, Field, Select, TextArea } from "@/components/ui";
import { ModelLoading, type ModelPickerOption } from "@/lib/api";
import type { ServedModel, SourceInput } from "@/lib/api/documents_transform";
import { useI18n } from "@/lib/i18n";

export const LANGUAGES: { value: string; label: string }[] = [
  { value: "en", label: "English" },
  { value: "fr", label: "French" },
  { value: "de", label: "German" },
  { value: "es", label: "Spanish" },
  { value: "it", label: "Italian" },
  { value: "pt", label: "Portuguese" },
  { value: "nl", label: "Dutch" },
  { value: "ar", label: "Arabic" },
  { value: "zh", label: "Chinese" },
];

export function ModelSelect({
  id,
  value,
  onChange,
  options,
  optional = false,
}: {
  id: string;
  value: string;
  onChange: (value: string) => void;
  options: ModelPickerOption[];
  optional?: boolean;
}) {
  return (
    <Select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
      {optional ? (
        <option value="">No model (diff only)</option>
      ) : (
        <option value="" disabled>
          Pick a model
        </option>
      )}
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </Select>
  );
}

/** Paste text or pick a file; the file wins when both are set. */
export function SourceField({
  id,
  label,
  value,
  onChange,
  rows = 10,
}: {
  id: string;
  label: string;
  value: SourceInput;
  onChange: (value: SourceInput) => void;
  rows?: number;
}) {
  const { t } = useI18n();
  const fileRef = useRef<HTMLInputElement>(null);
  return (
    <Field label={label} htmlFor={id}>
      {value.file ? (
        <div className="flex h-10 items-center justify-between rounded-md border border-border bg-muted/30 px-3 text-sm">
          <span className="flex min-w-0 items-center gap-2 text-foreground">
            <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
            <span className="truncate">{value.file.name}</span>
          </span>
          <button
            type="button"
            aria-label={t("Remove file")}
            className="text-muted-foreground hover:text-foreground"
            onClick={() => {
              onChange({ text: value.text });
              if (fileRef.current) fileRef.current.value = "";
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : (
        <TextArea
          id={id}
          rows={rows}
          value={value.text ?? ""}
          placeholder="Paste text here, or upload a file"
          onChange={(e) => onChange({ text: e.target.value })}
        />
      )}
      <label className="mt-2 inline-flex cursor-pointer items-center gap-1.5 text-xs text-accent hover:underline">
        <input
          ref={fileRef}
          type="file"
          className="sr-only"
          accept=".pdf,.txt,.md,.markdown,.csv,.tsv,.json,.html,.htm,.xml,.rst,.log"
          onChange={(e) => onChange({ text: value.text, file: e.target.files?.[0] ?? null })}
        />
        {t("Upload a file")}
      </label>
    </Field>
  );
}

export function hasSource(src: SourceInput): boolean {
  return Boolean(src.file || src.text?.trim());
}

export function errorText(e: unknown, t: (m: string, v?: Record<string, string | number>) => string): {
  tone: "err" | "info";
  message: string;
} {
  if (e instanceof ModelLoading) {
    return {
      tone: "info",
      message: t("Model '{name}' is starting. Run again in about {seconds}s.", {
        name: e.deployment,
        seconds: Math.ceil(e.etaSeconds),
      }),
    };
  }
  return { tone: "err", message: e instanceof Error ? e.message : String(e) };
}

export function RunMeta({
  model,
  latencyMs,
  extra,
}: {
  model: ServedModel | null;
  latencyMs: number;
  extra?: string[];
}) {
  const { t } = useI18n();
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      {model && <Badge tone="info">{model.served_model}</Badge>}
      <span>{t("{ms} ms", { ms: latencyMs.toLocaleString() })}</span>
      {extra?.map((item) => (
        <span key={item}>· {item}</span>
      ))}
    </div>
  );
}

export function Warnings({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <div className="space-y-2">
      {items.map((w) => (
        <Alert key={w} tone="warn">
          {w}
        </Alert>
      ))}
    </div>
  );
}

export function OutputActions({ text, filename }: { text: string; filename: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex items-center gap-2">
      <Button
        variant="secondary"
        size="sm"
        onClick={() => {
          void navigator.clipboard?.writeText(text).then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          });
        }}
      >
        {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
        {copied ? "Copied" : "Copy"}
      </Button>
      <Button
        variant="secondary"
        size="sm"
        onClick={() => {
          const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
          const a = document.createElement("a");
          a.href = url;
          a.download = filename;
          a.click();
          URL.revokeObjectURL(url);
        }}
      >
        <Download className="h-3.5 w-3.5" />
        Download
      </Button>
    </div>
  );
}
