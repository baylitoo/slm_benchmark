// The ADBI platform's product lines. The Studio is one app; a product is a
// lens over it: the top bar switches product, the sidebar shows that
// product's groups. Every section belongs to exactly one product (see
// SECTION_PRODUCT in components/shell/nav.ts).

import { Cpu, FileText, ShieldCheck, Workflow, type LucideIcon } from "lucide-react";

export type ProductId = "inference" | "documents" | "security" | "workflows";

export interface Product {
  id: ProductId;
  name: string;
  tagline: string;
  icon: LucideIcon;
  /** Section the product switcher opens. */
  home: string;
}

export const PRODUCTS: Product[] = [
  {
    id: "inference",
    name: "Inference",
    tagline: "Serve, route and benchmark small models on your own servers.",
    icon: Cpu,
    home: "playground",
  },
  {
    id: "documents",
    name: "Document Intelligence",
    tagline: "Parse, chunk, embed and extract from any document.",
    icon: FileText,
    home: "documents",
  },
  {
    id: "security",
    name: "AI Security",
    tagline: "Detect and anonymize personal data, guard every prompt.",
    icon: ShieldCheck,
    home: "security",
  },
  {
    id: "workflows",
    name: "Workflows",
    tagline: "Chain document and model steps, schedule them, watch every run.",
    icon: Workflow,
    home: "workflows",
  },
];

export function productById(id: ProductId): Product {
  return PRODUCTS.find((p) => p.id === id) ?? PRODUCTS[0];
}
