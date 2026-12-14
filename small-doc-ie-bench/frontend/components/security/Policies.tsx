"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Policies({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Policies" subtitle="Security rules applied automatically per API key." />;
}
