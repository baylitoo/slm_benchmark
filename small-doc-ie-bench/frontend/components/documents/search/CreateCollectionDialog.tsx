"use client";

import { useState } from "react";
import { Alert, Button, Dialog, Field, Select, TextInput } from "@/components/ui";
import { createCollection, type SearchCollection } from "@/lib/api/documents_search";
import type { ModelPickerOption } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

const NAME_PATTERN = /^[a-z0-9][a-z0-9_-]{0,63}$/;

export function CreateCollectionDialog({
  open,
  onClose,
  onCreated,
  embeddingOptions,
}: {
  open: boolean;
  onClose: () => void;
  onCreated: (collection: SearchCollection) => void;
  embeddingOptions: ModelPickerOption[];
}) {
  const { t } = useI18n();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [embeddingModel, setEmbeddingModel] = useState("");
  const [chunkSize, setChunkSize] = useState(1200);
  const [chunkOverlap, setChunkOverlap] = useState(150);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const nameValid = NAME_PATTERN.test(name);
  const overlapValid = chunkOverlap >= 0 && chunkOverlap < Math.floor(chunkSize / 2);
  const sizeValid = chunkSize >= 200 && chunkSize <= 8000;

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      const created = await createCollection({
        name,
        description,
        embedding_model: embeddingModel || null,
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      });
      setName("");
      setDescription("");
      onCreated(created);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="New collection"
      subtitle="A searchable set of documents with one embedding model."
      footer={
        <>
          <Button variant="secondary" size="sm" onClick={onClose}>
            {t("Cancel")}
          </Button>
          <Button
            size="sm"
            loading={busy}
            disabled={!nameValid || !overlapValid || !sizeValid}
            onClick={() => void submit()}
          >
            {t("Create collection")}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <Field
          label="Name"
          htmlFor="collection-name"
          required
          hint="Lowercase letters, digits, dashes and underscores."
        >
          <TextInput
            id="collection-name"
            value={name}
            onChange={(e) => setName(e.target.value.toLowerCase())}
            placeholder="contracts-2026"
          />
        </Field>
        <Field label="Description" htmlFor="collection-description">
          <TextInput
            id="collection-description"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />
        </Field>
        <Field
          label="Embedding model"
          htmlFor="collection-embedding"
          hint="Fixed once the collection exists. Without one, search is keyword-only."
        >
          <Select
            id="collection-embedding"
            value={embeddingModel}
            onChange={(e) => setEmbeddingModel(e.target.value)}
          >
            <option value="">Keyword only (no embeddings)</option>
            {embeddingOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </Select>
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Chunk size (characters)" htmlFor="collection-chunk-size">
            <TextInput
              id="collection-chunk-size"
              type="number"
              min={200}
              max={8000}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
            />
          </Field>
          <Field label="Overlap (characters)" htmlFor="collection-chunk-overlap">
            <TextInput
              id="collection-chunk-overlap"
              type="number"
              min={0}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))}
            />
          </Field>
        </div>
        {!overlapValid && <Alert tone="warn">Overlap must be less than half of the chunk size.</Alert>}
        {error && <Alert>{error}</Alert>}
      </div>
    </Dialog>
  );
}
