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
  return <PlannedPage title="Workflows" subtitle="Chain document and model steps, schedule them, watch every run." />;
}
