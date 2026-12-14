"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Pii({ active: _active }: { active: boolean }) {
  return <PlannedPage title="PII detection" subtitle="Find personal data in text and documents." />;
}
