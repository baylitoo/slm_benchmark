import type { Metadata } from "next";
import { UseCasesIndex } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Use cases",
  description: "Accounting, HR, insurance, legal, support and compliance workflows on self-hosted small models.",
};

export default function UseCasesPage() {
  return <UseCasesIndex />;
}
