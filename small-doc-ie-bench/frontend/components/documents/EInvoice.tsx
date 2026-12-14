"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function EInvoice({ active: _active }: { active: boolean }) {
  return (
    <PlannedPage
      title="E-invoicing"
      subtitle="Read, validate and produce Factur-X, UBL and CII invoices for the French e-invoicing reform."
    />
  );
}
