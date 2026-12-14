"use client";

import { Pii } from "./Pii";
import { Anonymize } from "./Anonymize";
import { Guardrails } from "./Guardrails";
import { Audit } from "./Audit";
import { Redact } from "./Redact";
import { Gateway } from "./Gateway";
import { Policies } from "./Policies";
import { Verify } from "./Verify";
import { Retention } from "./Retention";
import { Overview } from "./Overview";
import type { OnNavigate } from "../shell/types";

/** Security section: routes its sub-views (URL /security/{view}) to one component each. */
export function Security({
  active,
  view,
  onNavigate,
}: {
  active: boolean;
  view: string;
  onNavigate: OnNavigate;
}) {
  if (view === "pii") return <Pii active={active} />;
  if (view === "anonymize") return <Anonymize active={active} />;
  if (view === "guardrails") return <Guardrails active={active} />;
  if (view === "audit") return <Audit active={active} />;
  if (view === "redact") return <Redact active={active} />;
  if (view === "gateway") return <Gateway active={active} />;
  if (view === "policies") return <Policies active={active} />;
  if (view === "verify") return <Verify active={active} />;
  if (view === "retention") return <Retention active={active} />;
  return <Overview active={active} onNavigate={onNavigate} />;
}
