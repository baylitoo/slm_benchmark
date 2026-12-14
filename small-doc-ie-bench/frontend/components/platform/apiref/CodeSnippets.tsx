"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { Segmented } from "../../ui";
import { useI18n } from "@/lib/i18n";
import {
  curlSnippet,
  hasSdk,
  pythonSnippet,
  typescriptSnippet,
  type SnippetInput,
} from "@/lib/api/openapi";

type Lang = "curl" | "python" | "typescript";

export function CodeSnippets({ input }: { input: SnippetInput }) {
  const { t } = useI18n();
  const [lang, setLang] = useState<Lang>("curl");
  const [copied, setCopied] = useState(false);
  const code =
    lang === "curl" ? curlSnippet(input) : lang === "python" ? pythonSnippet(input) : typescriptSnippet(input);
  const note =
    lang === "python"
      ? hasSdk(input.op, "python")
        ? t("Uses the adbi_platform SDK.")
        : t("No SDK helper for this endpoint yet; plain httpx.")
      : lang === "typescript"
        ? hasSdk(input.op, "typescript")
          ? t("Uses the @adbi/platform SDK.")
          : t("No SDK helper for this endpoint yet; plain fetch.")
        : t("Export ADBI_API_KEY in your shell first.");

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch {
      /* clipboard unavailable (insecure context) */
    }
  }

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <Segmented<Lang>
          value={lang}
          onChange={setLang}
          options={[
            { value: "curl", label: "curl" },
            { value: "python", label: "Python" },
            { value: "typescript", label: "TypeScript" },
          ]}
        />
        <button
          type="button"
          onClick={copy}
          className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2 py-1 text-xs text-muted-foreground transition hover:text-foreground"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
          {t(copied ? "Copied" : "Copy")}
        </button>
      </div>
      <pre
        aria-label={t("{lang} example", { lang })}
        className="max-h-96 overflow-auto rounded-md border border-border bg-muted/40 p-3 font-mono text-[12px] leading-relaxed text-foreground"
      >
        {code}
      </pre>
      <p className="mt-1.5 text-[11px] text-muted-foreground">{note}</p>
    </div>
  );
}
