// Test helpers for the Builder: a small step catalog and the browser APIs the
// canvas needs that jsdom does not provide.

import type { StepKindInfo, StepParamInfo } from "@/lib/api/workflows";

const param = (name: string, patch: Partial<StepParamInfo> = {}): StepParamInfo => ({
  name,
  type: "string",
  required: false,
  default: null,
  help: "",
  options: [],
  picker: null,
  ...patch,
});

const INPUT = param("input", { type: "template", help: "What this step reads." });

export const TEST_CATALOG: StepKindInfo[] = [
  {
    kind: "parse",
    label: "Parse document",
    category: "documents",
    group: "documents",
    description: "Turn a PDF or image into text.",
    params: [
      param("strategy", { type: "select", default: "auto", options: ["auto", "ocr"] }),
      param("document", { type: "template" }),
    ],
    outputs: [
      { path: "text", type: "string", description: "Plain text of the whole document." },
      { path: "pages", type: "array", description: "One entry per page." },
    ],
  },
  {
    kind: "chunk",
    label: "Chunk text",
    category: "documents",
    group: "documents",
    description: "Split parsed text into chunks.",
    params: [param("size", { type: "integer", default: 512 }), INPUT],
    outputs: [{ path: "chunks", type: "array", description: "The chunks." }],
  },
  {
    kind: "extract",
    label: "Extract fields",
    category: "documents",
    group: "documents",
    description: "Fill a schema from the document.",
    params: [
      param("schema", { required: true, picker: "schema" }),
      param("model", { required: true, picker: "model" }),
      INPUT,
    ],
    outputs: [{ path: "data", type: "object", description: "The extracted fields." }],
  },
  {
    kind: "anonymize",
    label: "Anonymize",
    category: "security",
    group: "security",
    description: "Mask personal data.",
    params: [
      param("operators", { type: "select", default: "replace", options: ["replace", "mask"] }),
      param("reversible", { type: "boolean", default: false, help: "Keep a mapping." }),
      INPUT,
    ],
    outputs: [{ path: "text", type: "string", description: "The anonymized text." }],
  },
  {
    kind: "guardrails",
    label: "Guardrails",
    category: "security",
    group: "security",
    description: "Check text for unsafe content.",
    params: [param("checks", { type: "string_list", default: [] }), INPUT],
    outputs: [{ path: "verdict", type: "string", description: "allow or flag." }],
  },
  {
    kind: "chat",
    label: "Chat completion",
    category: "inference",
    group: "models",
    description: "Send a prompt to a chat deployment.",
    params: [
      param("model", { required: true, picker: "model" }),
      param("prompt", { type: "text", required: true }),
    ],
    outputs: [{ path: "text", type: "string", description: "The model's answer." }],
  },
  {
    kind: "http",
    label: "HTTP request",
    category: "integration",
    group: "output",
    description: "Call an outbound webhook.",
    params: [
      param("url", { required: true }),
      param("method", { type: "select", default: "POST", options: ["POST", "PUT", "GET"] }),
      param("body", { type: "text" }),
    ],
    outputs: [{ path: "status_code", type: "number", description: "HTTP status." }],
    writes_external: true,
  },
];

/** Installs the layout APIs React Flow reads at mount. Call once per test file. */
export function installCanvasStubs(): void {
  class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  class DOMMatrixStub {
    m22 = 1;
    constructor(transform?: string) {
      const scale = transform?.match(/scale\(([\d.]+)\)/);
      if (scale) this.m22 = Number(scale[1]);
    }
  }
  const g = globalThis as unknown as Record<string, unknown>;
  g.ResizeObserver ??= ResizeObserverStub;
  g.DOMMatrixReadOnly ??= DOMMatrixStub;
  if (typeof SVGElement !== "undefined") {
    const proto = SVGElement.prototype as unknown as Record<string, unknown>;
    proto.getBBox ??= () => ({ x: 0, y: 0, width: 0, height: 0 });
  }
  if (typeof Element !== "undefined") {
    const proto = Element.prototype as unknown as Record<string, unknown>;
    proto.scrollIntoView ??= () => {};
  }
}
