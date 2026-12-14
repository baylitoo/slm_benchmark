"use client";

import { Parse } from "./Parse";
import { Chunk } from "./Chunk";
import { Embed } from "./Embed";
import { Search } from "./Search";
import { Classify } from "./Classify";
import { Tables } from "./Tables";
import { Transform } from "./Transform";
import { Batch } from "./Batch";
import { EInvoice } from "./EInvoice";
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
  if (view === "search") return <Search active={active} />;
  if (view === "classify") return <Classify active={active} />;
  if (view === "tables") return <Tables active={active} />;
  if (view === "transform") return <Transform active={active} />;
  if (view === "batch") return <Batch active={active} />;
  if (view === "einvoice") return <EInvoice active={active} />;
  return <Overview active={active} onNavigate={onNavigate} />;
}
