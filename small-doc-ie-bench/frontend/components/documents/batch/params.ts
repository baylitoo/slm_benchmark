import type { BatchOperationId } from "@/lib/api/documents_batch";

/** One input of an operation's parameter form. */
export interface ParamField {
  key: string;
  label: string;
  kind: "text" | "select" | "list" | "checkbox" | "json";
  options?: string[];
  placeholder?: string;
  hint?: string;
  required?: boolean;
  initial?: string | boolean;
}

export type ParamValues = Record<string, string | boolean>;

const MODEL_HINT = "A deployment or model profile name.";
const TYPES_HINT = "Comma-separated, e.g. EMAIL, IBAN, PERSON. Empty = every built-in type.";

export const OPERATION_FIELDS: Record<BatchOperationId, ParamField[]> = {
  parse: [
    { key: "strategy", label: "Strategy", kind: "text", placeholder: "default" },
    { key: "pages", label: "Pages", kind: "text", placeholder: "1-3,5" },
    { key: "language", label: "Language", kind: "text", placeholder: "fr" },
  ],
  classify: [
    {
      key: "backend",
      label: "Classifier",
      kind: "select",
      options: ["rules", "encoder", "chat"],
      initial: "rules",
    },
    { key: "model", label: "Model", kind: "text", placeholder: "lfm2.5-350m", hint: MODEL_HINT },
    {
      key: "labels",
      label: "Labels",
      kind: "list",
      placeholder: "invoice, contract, payslip",
      hint: "Empty = the built-in business-documents preset.",
    },
    { key: "multi_label", label: "Allow several labels per document", kind: "checkbox" },
    { key: "per_page", label: "Also score each page", kind: "checkbox" },
  ],
  tables: [
    {
      key: "strategy",
      label: "Strategy",
      kind: "select",
      options: ["geometry", "ocr_layout", "vlm"],
      initial: "geometry",
    },
    { key: "pages", label: "Pages", kind: "text", placeholder: "1-3,5" },
    { key: "model", label: "Vision model", kind: "text", hint: "Only for the vlm strategy." },
    { key: "normalize_numbers", label: "Normalize numbers", kind: "checkbox" },
  ],
  extract: [
    { key: "schema_name", label: "Schema", kind: "text", initial: "invoice" },
    {
      key: "model_profile",
      label: "Model profile",
      kind: "text",
      placeholder: "nuextract3",
      hint: MODEL_HINT,
    },
    { key: "routing_policy", label: "Routing policy", kind: "text" },
    { key: "language", label: "Language", kind: "text", placeholder: "fr" },
    {
      key: "dynamic_schema",
      label: "Custom schema (JSON)",
      kind: "json",
      hint: "Optional. A schema spec to use instead of the named schema.",
    },
  ],
  pii: [
    { key: "entity_types", label: "Entity types", kind: "list", hint: TYPES_HINT },
    {
      key: "analyzers",
      label: "Analyzers",
      kind: "select",
      options: ["regex", "regex+model"],
      initial: "regex",
    },
    {
      key: "model",
      label: "Encoder model",
      kind: "text",
      placeholder: "gliner-multi-pii",
      hint: "Needed for regex+model.",
    },
  ],
  anonymize: [
    { key: "entity_types", label: "Entity types", kind: "list", hint: TYPES_HINT },
    {
      key: "default_operator",
      label: "Replace with",
      kind: "select",
      options: ["placeholder", "mask", "redact", "hash", "pseudonymize"],
      initial: "placeholder",
    },
  ],
  redact: [
    { key: "entity_types", label: "Entity types", kind: "list", hint: TYPES_HINT },
    { key: "terms", label: "Extra terms", kind: "list", placeholder: "Project Falcon, ACME" },
    {
      key: "analyzers",
      label: "Analyzers",
      kind: "select",
      options: ["regex", "regex+model"],
      initial: "regex",
    },
    { key: "guard_model", label: "Encoder model", kind: "text", placeholder: "gliner-multi-pii" },
    { key: "ocr", label: "OCR pages without a text layer", kind: "checkbox", initial: true },
  ],
  summarize: [
    {
      key: "model",
      label: "Model",
      kind: "text",
      placeholder: "lfm2.5-350m",
      required: true,
      hint: MODEL_HINT,
    },
    {
      key: "style",
      label: "Style",
      kind: "select",
      options: ["brief", "executive", "bullet", "structured"],
      initial: "brief",
    },
    {
      key: "length",
      label: "Length",
      kind: "select",
      options: ["short", "medium", "long"],
      initial: "medium",
    },
    { key: "language", label: "Language", kind: "text", placeholder: "auto" },
  ],
};

export function initialValues(op: BatchOperationId): ParamValues {
  const values: ParamValues = {};
  for (const field of OPERATION_FIELDS[op]) {
    values[field.key] = field.initial ?? (field.kind === "checkbox" ? false : "");
  }
  return values;
}

function splitList(value: string): string[] {
  return value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Form values -> the job's `params`; throws with a readable message on bad JSON. */
export function toParams(op: BatchOperationId, values: ParamValues): Record<string, unknown> {
  const params: Record<string, unknown> = {};
  for (const field of OPERATION_FIELDS[op]) {
    const raw = values[field.key];
    if (field.kind === "checkbox") {
      if (raw) params[field.key] = true;
      else if (field.initial === true) params[field.key] = false;
      continue;
    }
    const text = typeof raw === "string" ? raw.trim() : "";
    if (!text) continue;
    if (field.kind === "list") {
      const list = splitList(text);
      params[field.key] = field.key === "labels" ? list.map((name) => ({ name })) : list;
    } else if (field.kind === "json") {
      try {
        params[field.key] = JSON.parse(text);
      } catch {
        throw new Error(`${field.label} is not valid JSON`);
      }
    } else if (field.key === "analyzers") {
      params[field.key] = text.split("+");
    } else if (field.key === "default_operator") {
      params[field.key] = { op: text };
    } else {
      params[field.key] = text;
    }
  }
  return params;
}

/** The first required field left empty, or null. */
export function missingRequired(op: BatchOperationId, values: ParamValues): string | null {
  const field = OPERATION_FIELDS[op].find(
    (f) => f.required && !(typeof values[f.key] === "string" && String(values[f.key]).trim()),
  );
  return field ? field.label : null;
}
