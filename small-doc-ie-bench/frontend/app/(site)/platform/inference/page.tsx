import type { Metadata } from "next";
import { ProductPage } from "@/components/site/ProductPage";

export const metadata: Metadata = {
  title: "Inference",
  description: "Serve, route and benchmark small open models on your own fleet behind an OpenAI-compatible API.",
};

export default function InferencePage() {
  return <ProductPage id="inference" />;
}
