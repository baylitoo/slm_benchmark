import type { Metadata } from "next";
import { ProductPage } from "@/components/site/ProductPage";

export const metadata: Metadata = {
  title: "Workflows",
  description: "Chain document and model steps into scheduled pipelines with full run history.",
};

export default function WorkflowsPage() {
  return <ProductPage id="workflows" />;
}
