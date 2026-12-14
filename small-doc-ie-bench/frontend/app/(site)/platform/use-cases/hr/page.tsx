import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "HR & recruiting",
  description: "CV parsing into structured profiles with anonymised shortlisting.",
};

export default function HrUseCasePage() {
  return <UseCasePage id="hr" />;
}
