"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { ChevronDown, FileText } from "lucide-react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { fetchSampleFile, SAMPLES, samplesFor, type Sample, type SampleUse } from "@/lib/samples";
import { Button } from "../ui";

/** A sample the page ships itself, offered next to the shared synthetic documents. */
export interface BuiltInSample {
  id: string;
  title: string;
  text: string;
  filename?: string;
  mime?: string;
}

type Entry = { id: string; title: string; meta: string; sample?: Sample; builtIn?: BuiltInSample };

const KIND_LABEL: Record<Sample["kind"], string> = { pdf: "PDF", image: "PNG", text: "TXT" };

/** Text of a sample file (jsdom's File has no `text()`). */
export function readSampleText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the sample"));
    reader.readAsText(file);
  });
}

/**
 * "Try a sample": a secondary button opening a menu of the synthetic documents
 * that fit the page. The chosen one reaches `onSelect` as a File, exactly as
 * if it had been uploaded; `sample` is absent for a built-in entry.
 */
export function SamplePicker({
  use,
  filter,
  builtIn,
  titleOf,
  onSelect,
  label = "Try a sample",
  align = "right",
  disabled,
  className,
}: {
  use?: SampleUse;
  filter?: (sample: Sample) => boolean;
  builtIn?: BuiltInSample[];
  titleOf?: (sample: Sample) => string;
  onSelect: (file: File, sample?: Sample) => void | Promise<void>;
  label?: string;
  align?: "left" | "right";
  disabled?: boolean;
  className?: string;
}) {
  const { t } = useI18n();
  const menuId = useId();
  const root = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const entries = useMemo<Entry[]>(() => {
    const shared = (use ? samplesFor(use) : SAMPLES).filter((s) => (filter ? filter(s) : true));
    return [
      ...(builtIn ?? []).map((b) => ({ id: b.id, title: t(b.title), meta: t("Built-in"), builtIn: b })),
      ...shared.map((s) => ({
        id: s.id,
        title: titleOf ? t(titleOf(s)) : s.title,
        meta: `${KIND_LABEL[s.kind]} · ${s.language.toUpperCase()}`,
        sample: s,
      })),
    ];
  }, [use, filter, builtIn, titleOf, t]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  if (entries.length === 0) return null;

  async function pick(entry: Entry) {
    setOpen(false);
    setError(null);
    setLoading(true);
    try {
      if (entry.sample) {
        await onSelect(await fetchSampleFile(entry.sample), entry.sample);
      } else if (entry.builtIn) {
        const b = entry.builtIn;
        const mime = b.mime ?? "text/plain";
        await onSelect(new File([b.text], b.filename ?? `${b.id}.txt`, { type: mime }));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  function moveFocus(e: React.KeyboardEvent<HTMLUListElement>) {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>("button"));
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = e.key === "ArrowDown" ? at + 1 : at - 1;
    items[(next + items.length) % items.length]?.focus();
  }

  return (
    <div ref={root} className={cn("relative inline-block", className)}>
      <Button
        type="button"
        variant="secondary"
        size="sm"
        loading={loading}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((v) => !v)}
      >
        {!loading && <FileText className="h-3.5 w-3.5" />}
        {t(label)}
        <ChevronDown className="h-3.5 w-3.5" />
      </Button>
      {open && (
        <ul
          id={menuId}
          role="menu"
          aria-label={t(label)}
          onKeyDown={moveFocus}
          className={cn(
            "scroll-thin absolute z-30 mt-1 max-h-72 w-80 max-w-[calc(100vw-2rem)] overflow-auto rounded border border-border bg-card py-1 shadow-card",
            align === "right" ? "right-0" : "left-0",
          )}
        >
          {entries.map((entry, i) => (
            <li key={entry.id} role="none">
              <button
                type="button"
                role="menuitem"
                autoFocus={i === 0}
                onClick={() => void pick(entry)}
                className="flex w-full items-baseline justify-between gap-3 px-3 py-1.5 text-left text-[13px] text-foreground hover:bg-muted focus-visible:bg-muted focus-visible:outline-none"
              >
                <span className="min-w-0 truncate">{entry.title}</span>
                <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">{entry.meta}</span>
              </button>
            </li>
          ))}
          <li role="none" className="mt-1 border-t border-border px-3 pb-1 pt-1.5 text-[11px] text-muted-foreground">
            {t("Synthetic documents; every name and number is fictional.")}
          </li>
        </ul>
      )}
      {error && (
        <p role="alert" className="absolute right-0 z-20 mt-1 w-64 rounded border border-border bg-card px-2 py-1 text-xs text-muted-foreground shadow-card">
          {t("Could not load the sample.")} {error}
        </p>
      )}
    </div>
  );
}
