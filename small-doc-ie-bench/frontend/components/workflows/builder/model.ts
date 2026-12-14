import type {
  StepKindInfo,
  WorkflowDefinitionInput,
  WorkflowStep,
  WorkflowStepKind,
} from "@/lib/api/workflows";

export interface StarterTemplate {
  id: string;
  title: string;
  summary: string;
  spec: WorkflowDefinitionInput;
}

export const STARTER_TEMPLATES: StarterTemplate[] = [
  {
    id: "invoice-intake",
    title: "Invoice intake",
    summary: "Parse an invoice, extract its fields, then mask personal data.",
    spec: {
      name: "invoice-intake",
      description: "Parse an invoice, extract its fields, then mask personal data.",
      enabled: true,
      steps: [
        { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
        {
          id: "extract",
          kind: "extract",
          params: { schema: "invoice", model: "nuextract3", input: "{{steps.parse.output}}" },
        },
        {
          id: "anonymize",
          kind: "anonymize",
          params: { operators: "replace", reversible: true, input: "{{steps.extract.output}}" },
        },
      ],
    },
  },
  {
    id: "index-document",
    title: "Index a document",
    summary: "Parse a document, split it into chunks and embed them for search.",
    spec: {
      name: "index-document",
      description: "Parse a document, split it into chunks and embed them for search.",
      enabled: true,
      steps: [
        { id: "parse", kind: "parse", params: { strategy: "auto", document: "{{input.document}}" } },
        {
          id: "chunk",
          kind: "chunk",
          params: { strategy: "markdown", size: 512, overlap: 64, input: "{{steps.parse.output}}" },
        },
        { id: "embed", kind: "embed", params: { model: "", input: "{{steps.chunk.output}}" } },
      ],
    },
  },
];

export const EMPTY_WORKFLOW: WorkflowDefinitionInput = {
  name: "",
  description: "",
  enabled: true,
  steps: [],
};

export function stepOutputRef(id: string): string {
  return `{{steps.${id}.output}}`;
}

/** A step of `kind` with catalog defaults and an id unique among `steps`. */
export function newStep(
  kind: WorkflowStepKind,
  steps: WorkflowStep[],
  catalog: StepKindInfo[],
): WorkflowStep {
  const ids = new Set(steps.map((s) => s.id));
  let id: string = kind;
  for (let n = 2; ids.has(id); n++) id = `${kind}_${n}`;
  const info = catalog.find((c) => c.kind === kind);
  const params: Record<string, unknown> = {};
  for (const p of info?.params ?? []) {
    if (p.default !== null && p.default !== undefined) params[p.name] = p.default;
  }
  const previous = steps[steps.length - 1];
  if (previous && info?.params.some((p) => p.name === "input" && p.type === "template")) {
    params.input = stepOutputRef(previous.id);
  }
  return { id, kind, params };
}

export function moveStep(steps: WorkflowStep[], index: number, delta: -1 | 1): WorkflowStep[] {
  const target = index + delta;
  if (target < 0 || target >= steps.length) return steps;
  const next = [...steps];
  [next[index], next[target]] = [next[target], next[index]];
  return next;
}

/** Drops empty optional params so the saved spec stays minimal. */
export function cleanSpec(spec: WorkflowDefinitionInput): WorkflowDefinitionInput {
  return {
    ...spec,
    name: spec.name.trim(),
    steps: spec.steps.map((s) => ({
      ...s,
      params: Object.fromEntries(
        Object.entries(s.params).filter(([, v]) => v !== "" && v !== null && v !== undefined),
      ),
    })),
  };
}
