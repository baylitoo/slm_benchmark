"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Guardrails({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Guardrails" subtitle="Screen prompts for injection, jailbreaks and unsafe content." />;
}
