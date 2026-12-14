"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Schedules({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Schedules" subtitle="Run workflows on a schedule." />;
}
