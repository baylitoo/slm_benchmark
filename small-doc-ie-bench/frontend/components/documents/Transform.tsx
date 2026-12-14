"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Transform({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Summarize, translate, compare" subtitle="Summaries, translations and version diffs of your documents." />;
}
