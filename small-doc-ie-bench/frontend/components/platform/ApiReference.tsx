"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function ApiReference({ active: _active }: { active: boolean }) {
  return <PlannedPage title="API reference" subtitle="Every platform endpoint by product, with examples you can run." />;
}
