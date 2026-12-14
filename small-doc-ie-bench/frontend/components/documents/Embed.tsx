"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Embed({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Embed" subtitle="Vectorize documents: text chunks, page images or whole PDFs." />;
}
