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
  return <PlannedPage title="AI Security" subtitle="Detect and anonymize personal data, guard every prompt." />;
}
