// French copy for the platform v2 surfaces, one file per slice so parallel
// work never edits the same file. Spread into FR_MESSAGES (lib/i18n.fr.ts).
import { FR_SHELL } from "./shell";
import { FR_HOME } from "./home";
import { FR_DOCUMENTS_OVERVIEW, FR_SECURITY_OVERVIEW, FR_WORKFLOWS_OVERVIEW } from "./overviews";
import { FR_PARSE } from "./parse";
import { FR_CHUNK } from "./chunk";
import { FR_EMBED } from "./embed";
import { FR_PII } from "./pii";
import { FR_ANONYMIZE } from "./anonymize";
import { FR_GUARDRAILS } from "./guardrails";
import { FR_AUDIT } from "./audit";
import { FR_WORKFLOW_BUILDER } from "./workflowBuilder";
import { FR_WORKFLOW_RUNS } from "./workflowRuns";
import { FR_SCHEDULES } from "./schedules";
import { FR_SEARCH } from "./search";
import { FR_CLASSIFY } from "./classify";
import { FR_TABLES } from "./tables";
import { FR_TRANSFORM } from "./transform";
import { FR_REDACT } from "./redact";
import { FR_GATEWAY } from "./gateway";
import { FR_POLICIES } from "./policies";
import { FR_VERIFY } from "./verify";
import { FR_TRIGGERS } from "./triggers";
import { FR_TEMPLATES } from "./templates";
import { FR_CONNECTORS } from "./connectors";
import { FR_SAVINGS } from "./savings";
import { FR_API_REFERENCE } from "./apiReference";
import { FR_GETTING_STARTED } from "./gettingStarted";
import { FR_BATCH } from "./batch";
import { FR_RETENTION } from "./retention";
import { FR_EINVOICE } from "./einvoice";
import { FR_WORKFLOW_ASSISTANT } from "./workflowAssistant";
import { FR_RECOMMENDATIONS } from "./recommendations";
import { FR_WIRING } from "./wiring";

export const FR_PLATFORM: Record<string, string> = {
  ...FR_SHELL,
  ...FR_EINVOICE,
  ...FR_BATCH,
  ...FR_RETENTION,
  ...FR_API_REFERENCE,
  ...FR_GETTING_STARTED,
  ...FR_HOME,
  ...FR_DOCUMENTS_OVERVIEW,
  ...FR_SECURITY_OVERVIEW,
  ...FR_WORKFLOWS_OVERVIEW,
  ...FR_PARSE,
  ...FR_CHUNK,
  ...FR_EMBED,
  ...FR_PII,
  ...FR_ANONYMIZE,
  ...FR_GUARDRAILS,
  ...FR_AUDIT,
  ...FR_WORKFLOW_BUILDER,
  ...FR_WORKFLOW_RUNS,
  ...FR_SCHEDULES,
  ...FR_SEARCH,
  ...FR_CLASSIFY,
  ...FR_TABLES,
  ...FR_TRANSFORM,
  ...FR_REDACT,
  ...FR_GATEWAY,
  ...FR_POLICIES,
  ...FR_VERIFY,
  ...FR_TRIGGERS,
  ...FR_TEMPLATES,
  ...FR_CONNECTORS,
  ...FR_SAVINGS,
  ...FR_WORKFLOW_ASSISTANT,
  ...FR_RECOMMENDATIONS,
  ...FR_WIRING,
};
