import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { BrandLogo } from "./BrandLogo";

describe("BrandLogo", () => {
  it("renders the official wordmark at the requested size, keeping its aspect", () => {
    const { container } = render(<BrandLogo size="sm" />);
    expect(screen.getByRole("img", { name: "ADBI" })).toBeInTheDocument();
    const img = container.querySelector("img")!;
    expect(img.getAttribute("src")).toBe("/brand/adbi-logo.png");
    expect(img.getAttribute("height")).toBe("20");
    expect(img.getAttribute("width")).toBe("40");
  });

  it("names the platform when the product label is shown", () => {
    render(<BrandLogo showProduct />);
    expect(screen.getByRole("img", { name: "ADBI AI Platform" })).toBeInTheDocument();
    expect(screen.getByText("AI Platform")).toBeInTheDocument();
  });

  it("uses the square mark for the mark variant", () => {
    const { container } = render(<BrandLogo variant="mark" size="md" />);
    const img = container.querySelector("img")!;
    expect(img.getAttribute("src")).toBe("/brand/adbi-mark.svg");
    expect(img.getAttribute("width")).toBe("28");
  });
});
