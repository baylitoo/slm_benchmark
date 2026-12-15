"use client";

import { useEffect, useRef, useState } from "react";
import { FileText, Trash2, Upload } from "lucide-react";
import { Alert, Badge, Button, IconButton, type BadgeTone } from "@/components/ui";
import { ResultLine } from "@/components/patterns/ResultLine";
import { SamplePicker } from "@/components/patterns/SamplePicker";
import { Table, type Column } from "@/components/patterns/Table";
import { formatBytes } from "@/lib/api";
import {
  deleteCollectionDocument,
  listCollectionDocuments,
  uploadCollectionDocuments,
  type CollectionDocument,
  type IndexStatus,
} from "@/lib/api/documents_search";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";

const STATUS_TONE: Record<IndexStatus, BadgeTone> = {
  indexing: "info",
  ready: "ok",
  failed: "err",
};

export function DocumentsPanel({
  active,
  collection,
  onChanged,
}: {
  active: boolean;
  collection: string;
  onChanged: () => void;
}) {
  const { t } = useI18n();
  const input = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [indexing, setIndexing] = useState(false);
  // Poll quickly only while something is still being indexed.
  const docs = usePolling(() => listCollectionDocuments(collection), indexing ? 2500 : 20000, active);
  useEffect(() => {
    const now = (docs.data ?? []).some((d) => d.status === "indexing");
    if (indexing && !now) onChanged();
    setIndexing(now);
  }, [docs.data, indexing, onChanged]);

  async function upload(files: FileList | File[] | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    setError(null);
    try {
      await uploadCollectionDocuments(collection, Array.from(files));
      docs.refresh();
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(doc: CollectionDocument) {
    setError(null);
    try {
      await deleteCollectionDocument(collection, doc.id);
      docs.refresh();
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const columns: Column<CollectionDocument>[] = [
    {
      key: "filename",
      header: "Document",
      sortAccessor: (d) => d.filename,
      render: (d) => (
        <div className="min-w-0">
          <div className="flex items-center gap-2 font-medium text-foreground">
            <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
            <span className="truncate">{d.filename}</span>
          </div>
          {d.error && <div className="mt-0.5 text-xs text-rose-600 dark:text-rose-400">{d.error}</div>}
        </div>
      ),
    },
    {
      key: "status",
      header: "Status",
      sortAccessor: (d) => d.status,
      render: (d) => <Badge tone={STATUS_TONE[d.status] ?? "neutral"}>{t(d.status)}</Badge>,
    },
    {
      key: "pages",
      header: "Pages",
      sortAccessor: (d) => d.pages,
      render: (d) => <span className="tabular-nums">{d.pages || "-"}</span>,
    },
    {
      key: "chunks",
      header: "Chunks",
      sortAccessor: (d) => d.chunk_count,
      render: (d) => <span className="tabular-nums">{d.chunk_count || "-"}</span>,
    },
    {
      key: "size",
      header: "Size",
      sortAccessor: (d) => d.size_bytes,
      render: (d) => <span className="text-xs text-muted-foreground">{formatBytes(d.size_bytes)}</span>,
    },
    {
      key: "actions",
      header: "",
      className: "w-10 text-right",
      render: (d) => (
        <IconButton label="Remove document" onClick={() => void remove(d)}>
          <Trash2 className="h-4 w-4" />
        </IconButton>
      ),
    },
  ];

  const rows = docs.data;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">
          {t("PDF, TXT and MD files. Each upload is parsed, chunked and embedded in the background.")}
        </p>
        <input
          ref={input}
          type="file"
          multiple
          accept=".pdf,.txt,.md"
          className="hidden"
          aria-label={t("Upload documents")}
          onChange={(e) => void upload(e.target.files)}
        />
        <div className="flex items-center gap-2">
          <SamplePicker use="search" disabled={uploading} onSelect={(file) => upload([file])} />
          <Button size="sm" loading={uploading} onClick={() => input.current?.click()}>
            <Upload className="h-4 w-4" />
            {t("Upload documents")}
          </Button>
        </div>
      </div>
      {error && <Alert>{error}</Alert>}
      {rows && rows.length > 0 && (
        <ResultLine
          shown={rows.length}
          total={rows.length}
          noun="documents"
          onFetch={docs.refresh}
          fetching={docs.refreshing}
        />
      )}
      <Table
        columns={columns}
        rows={rows}
        getRowKey={(d) => String(d.id)}
        loading={docs.loading}
        error={docs.error}
        emptyLabel="No documents in this collection"
        emptyDescription="Upload PDFs or text files to make them searchable."
        emptyIcon={<Upload className="h-5 w-5" />}
      />
    </div>
  );
}
