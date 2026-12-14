"use client";

import { forwardRef } from "react";
import { FileText } from "lucide-react";
import { Badge } from "@/components/ui";
import { cn } from "@/lib/cn";
import type { SearchHit } from "@/lib/api/documents_search";
import { useI18n } from "@/lib/i18n";

/** One retrieved passage: source, page, score and snippet. */
export const HitCard = forwardRef<
  HTMLDivElement,
  { hit: SearchHit; marker?: number; highlighted?: boolean; expanded?: boolean }
>(function HitCard({ hit, marker, highlighted, expanded }, ref) {
  const { t } = useI18n();
  return (
    <div
      ref={ref}
      className={cn(
        "rounded-lg border bg-card p-3 transition",
        highlighted ? "border-accent ring-2 ring-accent/30" : "border-border",
      )}
    >
      <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs">
        {marker != null && (
          <span className="grid h-5 min-w-5 place-items-center rounded bg-accent/10 px-1 font-semibold text-accent">
            {marker}
          </span>
        )}
        <FileText className="h-3.5 w-3.5 text-muted-foreground" />
        <span className="truncate font-medium text-foreground">{hit.filename}</span>
        <span className="text-muted-foreground">{t("page {page}", { page: hit.page })}</span>
        <span className="ml-auto flex items-center gap-1.5">
          {hit.signals.map((s) => (
            <Badge key={s} className="px-1.5 py-0 text-[10px]">
              {s}
            </Badge>
          ))}
          <span className="font-mono tabular-nums text-muted-foreground" title={t("Fused score")}>
            {hit.rerank_score != null ? hit.rerank_score.toFixed(3) : hit.score.toFixed(4)}
          </span>
        </span>
      </div>
      <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">
        {expanded ? hit.text : hit.snippet}
      </p>
    </div>
  );
});
