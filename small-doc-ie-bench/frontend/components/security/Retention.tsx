"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Retention({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Data retention" subtitle="Retention rules, automatic purge and right-to-erasure requests." />;
}
