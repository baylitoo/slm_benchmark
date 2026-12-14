import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Customer support",
  description: "Ticket triage and PII masking before any frontier LLM.",
};

export default function SupportUseCasePage() {
  return <UseCasePage id="support" />;
}
