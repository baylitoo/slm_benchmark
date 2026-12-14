"use client";

import { PlannedPage } from "../patterns/PlannedPage";

export function Search({ active: _active }: { active: boolean }) {
  return <PlannedPage title="Search & Ask" subtitle="Index documents into collections, search them and ask questions with cited answers." />;
}
