"use client";

import { Binary, ClipboardCheck, FileSearch, FileText, ListTree, Scissors } from "lucide-react";
import { ProductOverview, type ProductOverviewConfig } from "../patterns/ProductOverview";
import type { OnNavigate } from "../shell/types";

const CONFIG: ProductOverviewConfig = {
  productId: "documents",
  name: "Document Intelligence",
  valueProp: "Turn PDFs and scans into clean text, retrieval-ready chunks, vectors and validated fields, on your own servers.",
  icon: FileText,
  primary: { label: "Parse a document", section: "documents", view: "parse" },
  secondary: { label: "Extract fields", section: "schemas" },
  capabilities: [
    {
      title: "Parse",
      description: "Read the PDF text layer, or OCR with Tesseract, PaddleOCR or an OCR vision model. Pick the strategy per document.",
      icon: FileSearch,
      section: "documents",
      view: "parse",
    },
    {
      title: "Chunk",
      description: "Split text with fixed, hierarchical, sentence, markdown or semantic chunking for retrieval.",
      icon: Scissors,
      section: "documents",
      view: "chunk",
    },
    {
      title: "Embed",
      description: "Vectorize text chunks, page images or native PDFs with the embedding models you serve.",
      icon: Binary,
      section: "documents",
      view: "embed",
    },
    {
      title: "Extract",
      description: "Pull typed fields into a JSON schema you define, validated on every response.",
      icon: ListTree,
      section: "schemas",
    },
    {
      title: "Review",
      description: "Check low-confidence extractions against the source page before they reach your systems.",
      icon: ClipboardCheck,
      section: "review",
      view: "documents",
    },
  ],
  steps: [
    { title: "Send a document", description: "Upload a PDF or image through the UI or the API." },
    { title: "Choose a strategy", description: "Text layer, OCR engine or vision model, then chunking and embedding settings." },
    { title: "Use the output", description: "Get markdown, chunks, vectors or schema-valid JSON back in one call." },
  ],
  api: {
    prefix: "/v1/documents",
    method: "POST",
    path: "/v1/documents/parse",
    description: "Parse a document to text and markdown.",
    args: [`-F "file=@invoice.pdf"`],
  },
};

export function Overview({ active, onNavigate }: { active: boolean; onNavigate: OnNavigate }) {
  return <ProductOverview config={CONFIG} active={active} onNavigate={onNavigate} />;
}
