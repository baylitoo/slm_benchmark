import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Insurance",
  description: "Claim intake with document classification, and ID document field extraction for KYC files.",
};

export default function InsuranceUseCasePage() {
  return <UseCasePage id="insurance" />;
}
