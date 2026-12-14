"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Tables({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Tables" subtitle="Pull tables out of documents as clean CSV or JSON." />;
}
