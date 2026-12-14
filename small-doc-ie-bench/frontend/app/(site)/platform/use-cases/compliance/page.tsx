import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Compliance & DPO",
  description: "GDPR erasure requests, retention rules, audit log and a privacy gateway for external LLMs.",
};

export default function ComplianceUseCasePage() {
  return <UseCasePage id="compliance" />;
}
