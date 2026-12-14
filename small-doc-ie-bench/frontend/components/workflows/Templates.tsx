"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Templates({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Templates" subtitle="Ready-made workflows for invoices, KYC, contracts, CVs and support tickets." />;
}
