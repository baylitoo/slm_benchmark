import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { existsSync } from "node:fs";
import path from "node:path";
import AccountingPage from "@/app/(site)/platform/use-cases/accounting/page";
import CompliancePage from "@/app/(site)/platform/use-cases/compliance/page";
import HrPage from "@/app/(site)/platform/use-cases/hr/page";
import InsurancePage from "@/app/(site)/platform/use-cases/insurance/page";
import LegalPage from "@/app/(site)/platform/use-cases/legal/page";
import SupportPage from "@/app/(site)/platform/use-cases/support/page";
import UseCasesIndexPage from "@/app/(site)/platform/use-cases/page";
import RoiRoute from "@/app/(site)/platform/roi/page";
import { productById } from "@/lib/products";
import { CONTACT_EMAIL } from "./content";
import { USE_CASE_PAGES, type UseCaseId } from "./use-cases";

const PAGES: Record<UseCaseId, () => React.JSX.Element> = {
  accounting: AccountingPage,
  hr: HrPage,
  insurance: InsurancePage,
  legal: LegalPage,
  support: SupportPage,
  compliance: CompliancePage,
};

describe("use-case pages", () => {
  it.each(USE_CASE_PAGES.map((u) => [u.id, u] as const))("%s renders its products, diagrams and CTAs", (id, uc) => {
    const Page = PAGES[id];
    const { unmount } = render(<Page />);

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(uc.headline);
    const products = screen.getAllByTestId("use-case-product");
    expect(products.map((a) => a.textContent)).toEqual(uc.products.map((p) => productById(p).name));
    products.forEach((a, i) => expect(a).toHaveAttribute("href", `/platform/${uc.products[i]}`));

    expect(screen.getAllByRole("img", { name: new RegExp(uc.flows[0].title) }).length).toBeGreaterThan(0);
    expect(screen.getByRole("link", { name: /talk to us about this use case/i }).getAttribute("href")).toMatch(
      new RegExp(`^mailto:${CONTACT_EMAIL}`),
    );
    expect(screen.getAllByRole("link", { name: /estimate your savings/i })[0]).toHaveAttribute("href", "/platform/roi");
    unmount();
  });

  it("index links every use case", () => {
    render(<UseCasesIndexPage />);
    const cards = screen.getAllByTestId("use-case-card");
    expect(cards).toHaveLength(USE_CASE_PAGES.length);
    USE_CASE_PAGES.forEach((u, i) =>
      expect(within(cards[i]).getByRole("link")).toHaveAttribute("href", `/platform/use-cases/${u.id}`),
    );
  });

  it("every use case and the ROI page are static route files", () => {
    const root = path.resolve(import.meta.dirname, "../../app/(site)/platform");
    for (const rel of ["use-cases", "roi", ...USE_CASE_PAGES.map((u) => `use-cases/${u.id}`)]) {
      expect(existsSync(path.join(root, rel, "page.tsx"))).toBe(true);
    }
  });
});

describe("ROI page", () => {
  it("recomputes the estimate when an input changes", () => {
    render(<RoiRoute />);
    // Claude Opus 5.5 in EUR: (3000 * 3.70 + 400 * 18.48) / 1e6 = 0.018492 per document
    expect(screen.getByText("Frontier API cost").nextSibling).toHaveTextContent("€925");
    fireEvent.change(screen.getByLabelText("Documents per month"), { target: { value: "100000" } });
    expect(screen.getByText("Frontier API cost").nextSibling).toHaveTextContent("€1,849");
    expect(screen.getByText(/Reference list prices as of 2026-12-14/)).toBeInTheDocument();
    // GPT-6.3 Astra: 8 / 40 USD -> 7.39 / 36.97 EUR, 0.036958 per document
    fireEvent.change(screen.getByLabelText("Reference model"), { target: { value: "gpt-6.3-astra" } });
    expect(screen.getByLabelText("Input tokens")).toHaveValue(7.39);
    expect(screen.queryByRole("option", { name: /text-embedding/ })).not.toBeInTheDocument();
    expect(screen.getByText("Frontier API cost").nextSibling).toHaveTextContent("€3,696");
    expect(screen.getByText(/not a quote/i)).toBeInTheDocument();
  });
});
