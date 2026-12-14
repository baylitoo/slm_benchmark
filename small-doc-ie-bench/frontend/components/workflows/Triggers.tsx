"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Triggers({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Triggers" subtitle="Start workflows from webhooks, watched folders and buckets." />;
}
