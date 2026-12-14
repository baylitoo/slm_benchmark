"use client";

import { useState } from "react";
import { Library, Plus } from "lucide-react";
import { Badge, Button } from "@/components/ui";
import { PageHeader } from "@/components/patterns/PageHeader";
import { ResultLine } from "@/components/patterns/ResultLine";
import { Table, type Column } from "@/components/patterns/Table";
import { listCollections, type SearchCollection } from "@/lib/api/documents_search";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";
import { CreateCollectionDialog } from "./CreateCollectionDialog";
import type { SearchModelOptions } from "./useModelOptions";

export function CollectionsList({
  active,
  models,
  onOpen,
}: {
  active: boolean;
  models: SearchModelOptions;
  onOpen: (name: string) => void;
}) {
  const { t } = useI18n();
  const [creating, setCreating] = useState(false);
  const collections = usePolling(listCollections, 10000, active);

  const columns: Column<SearchCollection>[] = [
    {
      key: "name",
      header: "Name",
      sortAccessor: (c) => c.name,
      render: (c) => (
        <div className="min-w-0">
          <div className="font-medium text-foreground">{c.name}</div>
          {c.description && (
            <div className="truncate text-xs text-muted-foreground">{c.description}</div>
          )}
        </div>
      ),
    },
    {
      key: "embedding",
      header: "Embedding model",
      render: (c) =>
        c.embedding_model ? (
          <span className="font-mono text-xs">{c.embedding_model}</span>
        ) : (
          <Badge>{t("Keyword only")}</Badge>
        ),
    },
    {
      key: "chunking",
      header: "Chunking",
      render: (c) => (
        <span className="text-xs text-muted-foreground">
          {t("{size} chars, {overlap} overlap", { size: c.chunk_size, overlap: c.chunk_overlap })}
        </span>
      ),
    },
    {
      key: "docs",
      header: "Documents",
      sortAccessor: (c) => c.doc_count,
      render: (c) => <span className="tabular-nums">{c.doc_count}</span>,
    },
    {
      key: "chunks",
      header: "Chunks",
      sortAccessor: (c) => c.chunk_count,
      render: (c) => <span className="tabular-nums">{c.chunk_count}</span>,
    },
  ];

  const rows = collections.data;
  return (
    <div>
      <PageHeader
        title="Search & Ask"
        subtitle="Index documents into collections, search them and ask questions with cited answers."
        actions={
          <Button size="sm" onClick={() => setCreating(true)}>
            <Plus className="h-4 w-4" />
            {t("New collection")}
          </Button>
        }
      />
      {rows && (
        <ResultLine
          shown={rows.length}
          total={rows.length}
          noun="collections"
          onFetch={collections.refresh}
          fetching={collections.refreshing}
        />
      )}
      <Table
        columns={columns}
        rows={rows}
        getRowKey={(c) => c.name}
        loading={collections.loading}
        error={collections.error}
        emptyLabel="No collections yet"
        emptyDescription="Create a collection, upload PDFs or text files, then search or ask questions over them."
        emptyIcon={<Library className="h-5 w-5" />}
        onRowClick={(c) => onOpen(c.name)}
      />
      <CreateCollectionDialog
        open={creating}
        onClose={() => setCreating(false)}
        embeddingOptions={models.embedding}
        onCreated={(c) => {
          setCreating(false);
          collections.refresh();
          onOpen(c.name);
        }}
      />
    </div>
  );
}
