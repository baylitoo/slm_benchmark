"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Savings({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Savings" subtitle="What your self-hosted traffic would have cost on frontier APIs." />;
}
