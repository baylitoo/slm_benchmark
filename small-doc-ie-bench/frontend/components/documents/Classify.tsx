"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Classify({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Classify & Split" subtitle="Recognize document types and split mixed PDF bundles into single documents." />;
}
