import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ProductSwitcher } from "./ProductSwitcher";

describe("ProductSwitcher", () => {
  it("keeps a compact icon for each product and hides names below the wide breakpoint", async () => {
    const onSelect = vi.fn();
    render(<ProductSwitcher product="security" onSelect={onSelect} />);
    const tab = screen.getByRole("button", { name: "AI Security" });
    expect(tab).toHaveAttribute("aria-current", "page");
    expect(tab.querySelector("svg")).toHaveClass("xl:hidden");
    expect(screen.getByText("AI Security")).toHaveClass("hidden", "xl:inline");
    await userEvent.click(screen.getByRole("button", { name: "Workflows" }));
    expect(onSelect).toHaveBeenCalledWith("workflows");
  });
});
