"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function GettingStarted({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Getting started" subtitle="Set up keys, models and your first document, PII and workflow runs." />;
}
