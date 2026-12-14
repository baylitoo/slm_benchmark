"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Verify({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Answer verification" subtitle="Check model answers against their sources and flag unsupported claims." />;
}
