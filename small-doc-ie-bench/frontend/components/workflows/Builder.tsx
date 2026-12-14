"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Builder({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Builder" subtitle="Compose steps into a workflow." />;
}
