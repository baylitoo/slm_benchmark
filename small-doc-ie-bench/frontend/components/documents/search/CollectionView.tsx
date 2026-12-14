"use client";

import { useCallback, useState } from "react";
import { ArrowLeft, FileStack, MessageSquareText, Search as SearchIcon, Trash2 } from "lucide-react";
import { Alert, Badge, Button, Card, Dialog, Segmented, Select } from "@/components/ui";
import { deleteCollection, listCollections } from "@/lib/api/documents_search";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { AskPanel } from "./AskPanel";
import { DocumentsPanel } from "./DocumentsPanel";
import { SearchPanel } from "./SearchPanel";
import type { SearchModelOptions } from "./useModelOptions";

type Tab = "documents" | "search" | "ask";

export function CollectionView({
  active,
  name,
  models,
  onBack,
}: {
  active: boolean;
  name: string;
  models: SearchModelOptions;
  onBack: () => void;
}) {
  const { t } = useI18n();
  const [tab, setTab] = useState<Tab>("documents");
  const [rerankModel, setRerankModel] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const collections = useAsync(`search-collections:${name}`, listCollections);
  const collection = collections.data?.find((c) => c.name === name) ?? null;
  const reload = collections.reload;
  const onChanged = useCallback(() => reload(), [reload]);

  async function remove() {
    setDeleting(true);
    setError(null);
    try {
      await deleteCollection(name);
      onBack();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setDeleting(false);
      setConfirmDelete(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <button
            type="button"
            onClick={onBack}
            className="mb-1 inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            {t("Collections")}
          </button>
          <h1 className="truncate text-xl font-semibold text-foreground">{name}</h1>
          {collection && (
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              {collection.description && <span>{collection.description}</span>}
              {collection.embedding_model ? (
                <Badge tone="info">{collection.embedding_model}</Badge>
              ) : (
                <Badge>{t("Keyword only")}</Badge>
              )}
              <span>
                {t("{docs} documents, {chunks} chunks", {
                  docs: collection.doc_count,
                  chunks: collection.chunk_count,
                })}
              </span>
            </div>
          )}
        </div>
        <Button variant="secondary" size="sm" onClick={() => setConfirmDelete(true)}>
          <Trash2 className="h-4 w-4" />
          {t("Delete collection")}
        </Button>
      </div>
      {error && <Alert>{error}</Alert>}

      <Card bodyClassName="pt-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <Segmented<Tab>
            value={tab}
            onChange={setTab}
            options={[
              { value: "documents", label: "Documents", icon: FileStack },
              { value: "search", label: "Search", icon: SearchIcon },
              { value: "ask", label: "Ask", icon: MessageSquareText },
            ]}
          />
          {tab !== "documents" && models.reranker.length > 0 && (
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              {t("Rerank with")}
              <Select
                className="h-8 w-56 text-xs"
                value={rerankModel}
                onChange={(e) => setRerankModel(e.target.value)}
                aria-label="Reranker"
              >
                <option value="">No reranking</option>
                {models.reranker.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </Select>
            </label>
          )}
        </div>
        {tab === "documents" && (
          <DocumentsPanel active={active} collection={name} onChanged={onChanged} />
        )}
        {tab === "search" && <SearchPanel collection={name} rerankModel={rerankModel} />}
        {tab === "ask" && (
          <AskPanel collection={name} rerankModel={rerankModel} chatOptions={models.chat} />
        )}
      </Card>

      <Dialog
        open={confirmDelete}
        onClose={() => setConfirmDelete(false)}
        title="Delete collection?"
        subtitle={name}
        footer={
          <>
            <Button variant="secondary" size="sm" onClick={() => setConfirmDelete(false)}>
              {t("Cancel")}
            </Button>
            <Button variant="danger" size="sm" loading={deleting} onClick={() => void remove()}>
              {t("Delete")}
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted-foreground">
          {t("Every indexed document and chunk in this collection is removed. This cannot be undone.")}
        </p>
      </Dialog>
    </div>
  );
}
