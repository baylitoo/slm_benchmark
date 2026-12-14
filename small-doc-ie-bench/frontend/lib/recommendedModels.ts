// Curated small models per platform use, shown as "Recommended for" badges and
// filter chips in the deploy Catalog. Repo ids, licenses and gating were checked
// against the Hugging Face API (2026-12), as were parameter counts where the API
// reports them (the ColPali-family sizes come from the model names).

export type RecommendedUse =
  | "pii"
  | "guardrails"
  | "classification"
  | "embedding"
  | "ocr"
  | "extraction"
  | "chat";

export const RECOMMENDED_USES: { value: RecommendedUse; label: string }[] = [
  { value: "pii", label: "PII" },
  { value: "guardrails", label: "Guardrails" },
  { value: "classification", label: "Classification" },
  { value: "embedding", label: "Embedding" },
  { value: "ocr", label: "OCR" },
  { value: "extraction", label: "Extraction" },
  { value: "chat", label: "Chat" },
];

/**
 * How the model reaches a deployment today.
 * - `store`: Seed from the Catalog, deploy from Models.
 * - `encoder`: served by `docie encoder` (classifier backends); no store
 *   family routes it yet, so Seed stays off.
 * - `unavailable`: no runtime in the platform yet.
 */
export type RecommendedServing = "store" | "encoder" | "unavailable";

export interface RecommendedModel {
  id: string;
  uses: RecommendedUse[];
  params: string;
  license: string;
  gated: boolean;
  serving: RecommendedServing;
  /** Store family to seed with; overrides the Hub-derived guess. */
  family?: string;
  note: string;
}

export const RECOMMENDED_MODELS: RecommendedModel[] = [
  {
    id: "urchade/gliner_multi_pii-v1",
    family: "encoder_gliner",
    uses: ["pii"],
    params: "~290M",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "Multilingual zero-shot PII NER; the default encoder.",
  },
  {
    id: "knowledgator/gliner-pii-base-v1.0",
    family: "encoder_gliner",
    uses: ["pii"],
    params: "~166M",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "Smaller GLiNER tuned for PII spans.",
  },
  {
    id: "fastino/GLiNER2-Guardrails-PII-Multi",
    family: "encoder_gliner2",
    uses: ["pii", "guardrails"],
    params: "307M",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "PII spans plus safety, toxicity and jailbreak moderation in one checkpoint.",
  },
  {
    id: "meta-llama/Llama-Prompt-Guard-2-22M",
    uses: ["guardrails"],
    params: "71M",
    license: "llama4",
    gated: true,
    serving: "encoder",
    note: "Prompt-injection classifier. Serve with `docie encoder --backend classifier`.",
  },
  {
    id: "meta-llama/Llama-Prompt-Guard-2-86M",
    uses: ["guardrails"],
    params: "279M",
    license: "llama4",
    gated: true,
    serving: "encoder",
    note: "Multilingual prompt-injection classifier. Serve with `docie encoder --backend classifier`.",
  },
  {
    id: "protectai/deberta-v3-base-prompt-injection-v2",
    uses: ["guardrails"],
    params: "184M",
    license: "apache-2.0",
    gated: false,
    serving: "encoder",
    note: "English prompt-injection classifier. Serve with `docie encoder --backend classifier`.",
  },
  {
    id: "knowledgator/gliclass-edge-v3.0",
    uses: ["classification"],
    params: "33M",
    license: "apache-2.0",
    gated: false,
    serving: "encoder",
    note: "Zero-shot labels. Needs the gliclass package on the serving node.",
  },
  {
    id: "knowledgator/gliclass-modern-base-v3.0",
    uses: ["classification"],
    params: "151M",
    license: "apache-2.0",
    gated: false,
    serving: "encoder",
    note: "Zero-shot labels, long context. Needs the gliclass package on the serving node.",
  },
  {
    id: "LiquidAI/LFM2.5-Embedding-350M-GGUF",
    family: "embedding",
    uses: ["embedding"],
    params: "354M",
    license: "lfm1.0",
    gated: false,
    serving: "store",
    note: "Text embeddings via llama-server.",
  },
  {
    id: "ggml-org/bge-m3-Q8_0-GGUF",
    family: "embedding",
    uses: ["embedding"],
    params: "567M",
    license: "mit",
    gated: false,
    serving: "store",
    note: "BGE-M3 dense text embeddings, multilingual, 8K context.",
  },
  {
    id: "rodion-m/multilingual-e5-small-gguf",
    family: "embedding",
    uses: ["embedding"],
    params: "118M",
    license: "mit",
    gated: false,
    serving: "store",
    note: "Community GGUF of intfloat/multilingual-e5-small.",
  },
  {
    id: "vidore/colqwen2.5-v0.2",
    uses: ["embedding"],
    params: "~3B",
    license: "mit",
    gated: false,
    serving: "unavailable",
    note: "Page-image retrieval (ColPali family). No runtime in the platform yet.",
  },
  {
    id: "vidore/colSmol-256M",
    uses: ["embedding"],
    params: "256M",
    license: "mit",
    gated: false,
    serving: "unavailable",
    note: "Small page-image retrieval (ColPali family). No runtime in the platform yet.",
  },
  {
    id: "sahilchachra/Unlimited-OCR-GGUF",
    family: "vision_ocr",
    uses: ["ocr"],
    params: "2.9B",
    license: "mit",
    gated: false,
    serving: "store",
    note: "Free-text OCR (vision_ocr family). Needs a recent llama-server.",
  },
  {
    id: "openbmb/MiniCPM-OCR-1.0-gguf",
    family: "minicpm_ocr",
    uses: ["ocr", "extraction"],
    params: "~0.8B",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "OCR plus key extraction (minicpm_ocr family).",
  },
  {
    id: "prithivMLmods/Xiaomi-OCR-0-GGUF",
    family: "xiaomi_ocr",
    uses: ["ocr", "extraction"],
    params: "~0.9B",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "Community GGUF of Xiaomi-OCR-0: OCR plus key extraction (xiaomi_ocr family).",
  },
  {
    id: "numind/NuExtract3-GGUF",
    family: "nuextract3",
    uses: ["extraction"],
    params: "4.3B",
    license: "apache-2.0",
    gated: false,
    serving: "store",
    note: "Schema-driven structured extraction from text and images.",
  },
  {
    id: "LiquidAI/LFM2.5-VL-1.6B-GGUF",
    family: "lfm2_vl",
    uses: ["ocr", "chat"],
    params: "1.6B",
    license: "lfm1.0",
    gated: false,
    serving: "store",
    note: "Small vision-language chat; reads documents.",
  },
  {
    id: "LiquidAI/LFM2.5-350M-GGUF",
    family: "lfm2",
    uses: ["chat"],
    params: "354M",
    license: "lfm1.0",
    gated: false,
    serving: "store",
    note: "Smallest LFM2.5 chat model.",
  },
  {
    id: "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
    family: "lfm2",
    uses: ["chat"],
    params: "1.2B",
    license: "lfm1.0",
    gated: false,
    serving: "store",
    note: "LFM2.5 instruct model for chat and agents.",
  },
];

const BY_ID = new Map(RECOMMENDED_MODELS.map((m) => [m.id.toLowerCase(), m]));

export function recommendationFor(id: string): RecommendedModel | undefined {
  return BY_ID.get(id.toLowerCase());
}

export function recommendedFor(use: RecommendedUse | "all"): RecommendedModel[] {
  return use === "all" ? RECOMMENDED_MODELS : RECOMMENDED_MODELS.filter((m) => m.uses.includes(use));
}
