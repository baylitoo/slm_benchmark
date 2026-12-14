"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Batch({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Batch jobs" subtitle="Run hundreds of documents through any document or security operation." />;
}
