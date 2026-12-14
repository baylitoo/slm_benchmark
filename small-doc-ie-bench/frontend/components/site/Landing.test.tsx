import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import { existsSync } from "node:fs";
import path from "node:path";
import PlatformLandingPage from "@/app/(site)/platform/page";
import SecurityPage from "@/app/(site)/platform/security/page";
import { SECTIONS } from "@/components/shell/nav";
import { PRODUCTS } from "@/lib/products";
import { CONTACT_EMAIL } from "./content";

describe("public site", () => {
  it("landing shows one card per product and both CTAs", () => {
    render(<PlatformLandingPage />);

    const cards = screen.getAllByTestId("product-card");
    expect(cards).toHaveLength(4);
    PRODUCTS.forEach((p, i) => {
      expect(within(cards[i]).getByRole("link")).toHaveAttribute("href", `/platform/${p.id}`);
    });

    for (const link of screen.getAllByRole("link", { name: /open the console/i })) {
      expect(link).toHaveAttribute("href", "/home");
    }
    expect(screen.getAllByRole("link", { name: /contact/i })[0]).toHaveAttribute("href", `mailto:${CONTACT_EMAIL}`);
  });

  it("product page renders its example call and FAQ", () => {
    render(<SecurityPage />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Keep personal data out of every prompt.");
    expect(screen.getByText(/\/v1\/security\/pii\/detect/, { selector: "code" })).toBeInTheDocument();
    expect(screen.getByText("Does detection run on my servers?")).toBeInTheDocument();
  });

  it("/platform pages are static routes the studio never claims", () => {
    expect(SECTIONS as readonly string[]).not.toContain("platform");
    const root = path.resolve(import.meta.dirname, "../../app/(site)/platform");
    for (const id of ["", ...PRODUCTS.map((p) => p.id)]) {
      expect(existsSync(path.join(root, id, "page.tsx"))).toBe(true);
    }
  });
});
