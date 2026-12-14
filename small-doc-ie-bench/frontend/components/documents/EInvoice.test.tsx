import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { EInvoice } from "@/components/documents/EInvoice";
import * as einvoice from "@/lib/api/documents_einvoice";

vi.mock("@/lib/api/documents_einvoice", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api/documents_einvoice")>()),
  parseEInvoice: vi.fn(),
}));

const party = (name: string) => ({ name, siren: "732829320", address: { country_code: "FR" } });

describe("EInvoice", () => {
  beforeEach(() => vi.mocked(einvoice.parseEInvoice).mockReset());

  it("shows the detected format, totals and rule findings of a dropped invoice", async () => {
    vi.mocked(einvoice.parseEInvoice).mockResolvedValue({
      format: "factur-x",
      profile: "EN16931",
      guideline_id: "urn:cen.eu:en16931:2017",
      attachment_name: "factur-x.xml",
      attachments: ["factur-x.xml"],
      notes: [],
      invoice: {
        number: "F2026-0042",
        currency: "EUR",
        seller: party("Atelier Numérique SAS"),
        buyer: party("Industries Lumière SA"),
        lines: [{ line_id: "1", name: "Conseil", quantity: "3", net_amount: "450.00" }],
        vat_breakdown: [{ category: "S", rate: "20", basis_amount: "450.00", tax_amount: "90.00" }],
        totals: { due_payable: "1100.00" },
        payment: {},
      },
      validation: {
        profile: "EN16931",
        valid: false,
        errors: 1,
        warnings: 0,
        findings: [
          { rule: "BR-CO-15", severity: "error", field: "BT-112", message: "Total with VAT is off.", message_fr: "x" },
        ],
      },
    });
    render(<EInvoice active />);
    const file = new File(["%PDF"], "f.pdf", { type: "application/pdf" });
    await userEvent.upload(screen.getByTestId("einvoice-file"), file);

    expect(await screen.findByText("Factur-X (PDF + CII)")).toBeInTheDocument();
    expect(screen.getByText("Profile EN16931")).toBeInTheDocument();
    expect(screen.getByText("BR-CO-15")).toBeInTheDocument();
    expect(screen.getByText("Total with VAT is off.")).toBeInTheDocument();
    expect(screen.getByText("Conseil")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Export CII XML/ })).toBeInTheDocument();
  });
});
