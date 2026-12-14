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

export const FR_PLATFORM: Record<string, string> = {
  ...FR_SHELL,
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
};
