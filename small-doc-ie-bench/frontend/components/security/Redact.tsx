"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Redact({ active: _active }: { active: boolean }) {
  return <PlannedPage title="PDF redaction" subtitle="Black out personal data directly on the PDF, page by page." />;
}
