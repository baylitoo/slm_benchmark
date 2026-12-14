import type { Metadata } from "next";
import { ProductPage } from "@/components/site/ProductPage";

export const metadata: Metadata = {
  title: "AI Security",
  description: "Detect and anonymize personal data, guard prompts and audit every decision, self-hosted.",
};

export default function SecurityPage() {
  return <ProductPage id="security" />;
}
