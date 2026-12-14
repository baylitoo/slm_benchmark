import type { Metadata } from "next";
import { ProductPage } from "@/components/site/ProductPage";

export const metadata: Metadata = {
  title: "Document Intelligence",
  description: "Parse, chunk, embed and extract structured data from PDFs and scans on your own servers.",
};

export default function DocumentsPage() {
  return <ProductPage id="documents" />;
}
