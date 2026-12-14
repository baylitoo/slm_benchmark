"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Runs({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Runs" subtitle="Every workflow run, step by step." />;
}
