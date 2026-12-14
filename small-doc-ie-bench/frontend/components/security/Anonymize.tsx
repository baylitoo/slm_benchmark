"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Anonymize({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Anonymize" subtitle="Mask, redact or pseudonymize personal data, reversibly." />;
}
