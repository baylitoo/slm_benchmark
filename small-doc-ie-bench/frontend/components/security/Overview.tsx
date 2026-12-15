"use client";

import { EyeOff, ScanEye, ScrollText, ShieldAlert, ShieldCheck } from "lucide-react";
import { ProductOverview, type ProductOverviewConfig } from "../patterns/ProductOverview";
import type { OnNavigate } from "../shell/types";

const CONFIG: ProductOverviewConfig = {
  productId: "security",
  name: "AI Security",
  valueProp: "Find and protect personal data, and block unsafe prompts before they reach a model, with every decision logged.",
  icon: ShieldCheck,
  primary: { label: "Detect PII", section: "security", view: "pii" },
  secondary: { label: "Anonymize text", section: "security", view: "anonymize" },
  capabilities: [
    {
      title: "PII detection",
      description: "Regex rules for structured identifiers plus small NER models for names, addresses and organizations.",
      icon: ScanEye,
      section: "security",
      view: "pii",
    },
    {
      title: "Anonymize",
      description: "Replace detected spans with reversible placeholders, masks, hashes or consistent pseudonyms.",
      icon: EyeOff,
      section: "security",
      view: "anonymize",
    },
    {
      title: "Guardrails",
      description: "Flag prompt injection, jailbreak attempts and leaked secrets before a request is served.",
      icon: ShieldAlert,
      section: "security",
      view: "guardrails",
    },
    {
      title: "Audit log",
      description: "Every detection and block, with the key, the rule and the time, ready for compliance review.",
      icon: ScrollText,
      section: "security",
      view: "audit",
    },
  ],
  steps: [
    { title: "Send text", description: "Prompts, documents or model outputs through the UI or the API." },
    { title: "Detect and decide", description: "Rules and small models find PII, injections and secrets." },
    { title: "Act and record", description: "Anonymize or block, and write the decision to the audit log." },
  ],
  api: {
    prefix: "/v1/security",
    method: "POST",
    path: "/v1/security/pii/detect",
    description: "Detect personal data spans in text.",
    args: [
      `-H "Content-Type: application/json"`,
      `-d '{"text": "Contact Jane Doe at jane.doe@example.com"}'`,
    ],
  },
};

export function Overview({ active, onNavigate }: { active: boolean; onNavigate: OnNavigate }) {
  return <ProductOverview config={CONFIG} active={active} onNavigate={onNavigate} />;
}
