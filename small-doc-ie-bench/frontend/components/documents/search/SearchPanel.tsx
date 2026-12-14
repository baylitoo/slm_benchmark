"use client";

import { useState } from "react";
import { Search as SearchIcon } from "lucide-react";
import { Alert, Button, EmptyState, TextInput } from "@/components/ui";
import { searchCollection, type SearchResult } from "@/lib/api/documents_search";
import { useI18n } from "@/lib/i18n";
import { HitCard } from "./HitCard";

export function SearchPanel({
  collection,
  rerankModel,
}: {
  collection: string;
  rerankModel: string;
}) {
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<SearchResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await searchCollection(collection, query.trim(), { rerankModel }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-3">
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <TextInput
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search this collection..."
          aria-label="Search query"
        />
        <Button type="submit" loading={busy} disabled={!query.trim()}>
          <SearchIcon className="h-4 w-4" />
          {t("Search")}
        </Button>
      </form>
      {error && <Alert>{error}</Alert>}
      {result?.warnings.map((w) => (
        <Alert key={w} tone="warn">
          {w}
        </Alert>
      ))}
      {result && result.hits.length === 0 && (
        <EmptyState
          title="No matching passages"
          description="Try other words, or check that the documents finished indexing."
        />
      )}
      {result && result.hits.length > 0 && (
        <>
          <p className="text-xs text-muted-foreground">
            {t("{n} passages, hybrid keyword + vector ranking", { n: result.hits.length })}
          </p>
          <div className="space-y-2">
            {result.hits.map((hit) => (
              <HitCard key={hit.chunk_id} hit={hit} />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
