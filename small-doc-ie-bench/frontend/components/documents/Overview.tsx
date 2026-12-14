"use client";

import { PlannedPage } from "../patterns/PlannedPage";
import type { OnNavigate } from "../shell/types";

export function Overview({
  active: _active,
  onNavigate: _onNavigate,
}: {
  active: boolean;
  onNavigate: OnNavigate;
}) {
  return <PlannedPage title="Document Intelligence" subtitle="Parse, chunk, embed and extract from any document." />;
}
