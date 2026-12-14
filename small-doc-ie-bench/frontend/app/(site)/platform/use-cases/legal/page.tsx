import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Legal",
  description: "Contract clause extraction, version comparison and review on your own servers.",
};

export default function LegalUseCasePage() {
  return <UseCasePage id="legal" />;
}
