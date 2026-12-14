import type { Metadata } from "next";
import { UseCasePage } from "@/components/site/UseCases";

export const metadata: Metadata = {
  title: "Accounting & finance",
  description: "Supplier invoice intake, Factur-X and UBL reception with EN 16931 validation, and bank statement categorisation.",
};

export default function AccountingUseCasePage() {
  return <UseCasePage id="accounting" />;
}
