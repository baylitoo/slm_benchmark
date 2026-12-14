"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Gateway({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Privacy gateway" subtitle="Send prompts to any frontier model with personal data masked and restored." />;
}
