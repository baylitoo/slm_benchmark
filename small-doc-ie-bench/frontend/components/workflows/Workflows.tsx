"use client";

import { Builder } from "./Builder";
import { Schedules } from "./Schedules";
import { Runs } from "./Runs";
import { Overview } from "./Overview";
import type { OnNavigate } from "../shell/types";

/** Workflows section: routes its sub-views (URL /workflows/{view}) to one component each. */
export function Workflows({
  active,
  view,
  onNavigate,
}: {
  active: boolean;
  view: string;
  onNavigate: OnNavigate;
}) {
  if (view === "builder") return <Builder active={active} />;
  if (view === "schedules") return <Schedules active={active} />;
  if (view === "runs") return <Runs active={active} />;
  return <Overview active={active} onNavigate={onNavigate} />;
}
