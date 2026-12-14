"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Chunk({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Chunk" subtitle="Split parsed documents into retrieval-ready chunks." />;
}
