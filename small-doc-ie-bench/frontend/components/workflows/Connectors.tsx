"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Connectors({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Connectors" subtitle="Send workflow results to webhooks, buckets and email." />;
}
