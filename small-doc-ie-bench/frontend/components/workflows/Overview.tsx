"use client";

import { CalendarClock, ListChecks, Workflow } from "lucide-react";
import { ProductOverview, type ProductOverviewConfig } from "../patterns/ProductOverview";
import type { OnNavigate } from "../shell/types";

const CONFIG: ProductOverviewConfig = {
  productId: "workflows",
  name: "Workflows",
  valueProp: "Chain parsing, extraction, security and model steps into pipelines that run on demand or on a schedule.",
  icon: Workflow,
  primary: { label: "Build a workflow", section: "workflows", view: "builder" },
  secondary: { label: "View runs", section: "workflows", view: "runs" },
  capabilities: [
    {
      title: "Builder",
      description: "Define ordered steps; each step can use the output of the steps before it.",
      icon: Workflow,
      section: "workflows",
      view: "builder",
    },
    {
      title: "Schedules",
      description: "Trigger a workflow on a cron schedule, with its input fixed in advance.",
      icon: CalendarClock,
      section: "workflows",
      view: "schedules",
    },
    {
      title: "Runs",
      description: "Follow each run step by step, with inputs, outputs, timings and errors.",
      icon: ListChecks,
      section: "workflows",
      view: "runs",
    },
  ],
  steps: [
    { title: "Define the steps", description: "Pick step types and set their parameters in the builder." },
    { title: "Trigger a run", description: "From the UI, an API call or a schedule." },
    { title: "Inspect the result", description: "Every run keeps its per-step output and errors." },
  ],
  pipelines: [
    { title: "Invoice intake", steps: ["parse", "extract", "anonymize"] },
    { title: "Index a document", steps: ["parse", "chunk", "embed"] },
  ],
  api: {
    prefix: "/v1/workflows",
    method: "POST",
    path: "/v1/workflows/invoice-intake/runs",
    description: "Start a run of a saved workflow.",
    args: [
      `-H "Content-Type: application/json"`,
      `-d '{"input": {"document_url": "https://example.com/invoice.pdf"}}'`,
    ],
  },
};

export function Overview({ active, onNavigate }: { active: boolean; onNavigate: OnNavigate }) {
  return <ProductOverview config={CONFIG} active={active} onNavigate={onNavigate} />;
}
