"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Audit({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Audit log" subtitle="Every security decision, who made it and on what." />;
}
