"use client";

import { Parse } from "./Parse";
import { Chunk } from "./Chunk";
import { Embed } from "./Embed";
import { Overview } from "./Overview";
import type { OnNavigate } from "../shell/types";

/** Documents section: routes its sub-views (URL /documents/{view}) to one component each. */
export function Documents({
  active,
  view,
  onNavigate,
}: {
  active: boolean;
  view: string;
  onNavigate: OnNavigate;
}) {
  if (view === "parse") return <Parse active={active} />;
  if (view === "chunk") return <Chunk active={active} />;
  if (view === "embed") return <Embed active={active} />;
  return <Overview active={active} onNavigate={onNavigate} />;
}
