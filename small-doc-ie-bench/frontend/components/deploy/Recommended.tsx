"use client";

import { Sparkles } from "lucide-react";
import { searchCatalog, type CatalogCard } from "@/lib/api";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import {
  RECOMMENDED_USES,
  recommendationFor,
  recommendedFor,
  type RecommendedModel,
  type RecommendedUse,
} from "@/lib/recommendedModels";

export type RecommendedFilter = RecommendedUse | "all" | "";

const USE_LABEL = new Map(RECOMMENDED_USES.map((u) => [u.value, u.label]));

/** Chip row: "" browses the Hub, anything else shows the curated list. */
export function RecommendedChips({
  value,
  onChange,
}: {
  value: RecommendedFilter;
  onChange: (next: RecommendedFilter) => void;
}) {
  const { t } = useI18n();
  const chips: { value: RecommendedFilter; label: string }[] = [
    { value: "", label: "Browse Hub" },
    { value: "all", label: "All recommended" },
    ...RECOMMENDED_USES,
  ];
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={t("Recommended for")}>
      <span className="mr-1 inline-flex items-center gap-1 text-xs text-muted-foreground">
        <Sparkles className="h-3.5 w-3.5 text-accent" />
        {t("Recommended for")}
      </span>
      {chips.map((chip) => {
        const on = value === chip.value;
        return (
          <button
            key={chip.value || "hub"}
            type="button"
            aria-pressed={on}
            onClick={() => onChange(chip.value)}
            className={cn(
              "rounded-full border px-2.5 py-0.5 text-xs transition-colors",
              on
                ? "border-accent bg-accent text-accent-foreground"
                : "border-border bg-card text-muted-foreground hover:text-foreground",
            )}
          >
            {t(chip.label)}
          </button>
        );
      })}
    </div>
  );
}

/** "Recommended for" badges for a Hub id, nothing when it is not curated. */
export function RecommendedBadges({ id }: { id: string }) {
  const { t } = useI18n();
  const rec = recommendationFor(id);
  if (!rec) return null;
  return (
    <span className="mt-0.5 flex flex-wrap items-center gap-1" title={t(rec.note)}>
      {rec.uses.map((use) => (
        <span
          key={use}
          className="inline-flex items-center rounded-full border border-accent/30 bg-accent/10 px-2 py-px text-[10px] font-medium text-accent"
        >
          {t(USE_LABEL.get(use) ?? use)}
        </span>
      ))}
    </span>
  );
}

/** Why Seed is off for a curated model, or null when it can be seeded. */
export function recommendedSeedBlock(id: string): string | null {
  const rec = recommendationFor(id);
  if (!rec || rec.serving === "store") return null;
  return rec.note;
}

function fallbackCard(rec: RecommendedModel): CatalogCard {
  return {
    id: rec.id,
    downloads: null,
    downloads_all_time: null,
    likes: null,
    trending_score: null,
    gated: rec.gated,
    tags: [],
    pipeline_tag: null,
    library_name: null,
    created_at: null,
    last_modified: null,
    license: rec.license,
    architecture: null,
    params: null,
    param_label: rec.params,
    size_est_bytes: null,
    verdict: null,
    family: null,
    reason: "",
    runtime_note: null,
    prelim: true,
    fits_node: null,
    node_available_bytes: null,
  };
}

/**
 * The curated models for a chip, each enriched by the catalog search so tier,
 * fit and family stay real. A lookup that fails or misses keeps the curated
 * facts. Models that cannot be seeded carry their serving note.
 */
export async function loadRecommendedCards(use: RecommendedUse | "all"): Promise<CatalogCard[]> {
  return Promise.all(
    recommendedFor(use).map(async (rec) => {
      let card = fallbackCard(rec);
      try {
        const hits = await searchCatalog({ query: rec.id, gguf_only: false, limit: 5 });
        const hit = hits.find((c) => c.id.toLowerCase() === rec.id.toLowerCase());
        if (hit) {
          // The Hub reports "other" for named licenses (llama4, lfm1.0).
          const license = hit.license && hit.license !== "other" ? hit.license : rec.license;
          card = { ...hit, license, gated: hit.gated || rec.gated };
        }
      } catch {
        // Keep the curated facts.
      }
      if (rec.family) card = { ...card, family: rec.family };
      if (rec.serving !== "store") card = { ...card, runtime_note: rec.note };
      if (!card.param_label) card = { ...card, param_label: rec.params };
      return card;
    }),
  );
}
