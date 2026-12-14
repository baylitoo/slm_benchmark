import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SWRConfig } from "swr";
import { describe, expect, it, vi } from "vitest";
import { ApiUnavailable } from "@/lib/api/core";
import type { WorkflowTemplate, WorkflowTemplateSummary } from "@/lib/api/workflow_templates";

const SUMMARIES: WorkflowTemplateSummary[] = [
  {
    id: "invoice-intake",
    title: "Invoice intake",
    industry: "finance",
    summary: "Supplier invoice to structured lines, totals and a consistency check.",
    step_kinds: ["extract", "chat"],
    schema_names: ["supplier_invoice"],
    models: ["nuextract3", "lfm25_350m"],
  },
  {
    id: "cv-parsing-anonymized",
    title: "Anonymized CV parsing",
    industry: "hr",
    summary: "Blind-hiring profile: personal data masked before extraction.",
    step_kinds: ["anonymize", "extract"],
    schema_names: ["candidate_resume"],
    models: ["gliner-multi-pii", "nuextract3"],
  },
];

const DETAIL: WorkflowTemplate = {
  id: "invoice-intake",
  title: "Invoice intake",
  industry: "finance",
  summary: SUMMARIES[0].summary,
  description: "Extracts supplier, dates, line items, tax and totals from an invoice.",
  inputs: [{ name: "text", description: "Invoice text (from Parse)", example: "" }],
  workflow: {
    name: "invoice-intake",
    description: "",
    steps: [
      { id: "extract", kind: "extract", params: { model_profile: "nuextract3" } },
      { id: "check", kind: "chat", params: { model: "lfm25_350m" } },
    ],
  },
  schemas: [{ document_type: "supplier_invoice", fields: [{ name: "invoice_number", type: "string" }] }],
  sample_output: { invoice_number: "FA-2026-0412" },
  recommended_models: [{ model: "nuextract3", label: "NuExtract 3", role: "Structured extraction" }],
};

const install = vi.fn();

vi.mock("@/lib/api/workflow_templates", () => ({
  listWorkflowTemplates: vi.fn(async () => SUMMARIES),
  getWorkflowTemplate: vi.fn(async () => DETAIL),
  installWorkflowTemplate: (...args: unknown[]) => install(...args),
}));

import { Templates } from "./Templates";

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <Templates active />
    </SWRConfig>,
  );
}

describe("Templates", () => {
  it("filters by industry and installs a template from its detail sheet", async () => {
    install.mockResolvedValueOnce({
      template: "invoice-intake",
      workflow: { name: "ap-invoices", description: "", steps: [] },
      schemas: [{ name: "supplier_invoice", status: "created" }],
    });
    renderPage();
    await screen.findByText("Invoice intake");
    fireEvent.click(screen.getByRole("button", { name: "HR" }));
    expect(screen.queryByText("Invoice intake")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "HR" }));

    fireEvent.click(screen.getByText("Invoice intake"));
    expect(await screen.findByText(/"FA-2026-0412"/)).toBeInTheDocument();
    expect(screen.getByText("supplier_invoice")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Workflow name"), { target: { value: "ap-invoices" } });
    fireEvent.click(screen.getByRole("button", { name: "Install template" }));
    await waitFor(() => expect(install).toHaveBeenCalledWith("invoice-intake", "ap-invoices"));
    expect(await screen.findByText(/Installed as ap-invoices/)).toBeInTheDocument();
  });

  it("explains when the server cannot install templates yet", async () => {
    install.mockRejectedValueOnce(new ApiUnavailable(501, "not available"));
    renderPage();
    fireEvent.click(await screen.findByText("Invoice intake"));
    await screen.findByText(/"FA-2026-0412"/);
    fireEvent.click(screen.getByRole("button", { name: "Install template" }));
    expect(await screen.findByText(/Workflow definitions are not available/)).toBeInTheDocument();
  });
});
