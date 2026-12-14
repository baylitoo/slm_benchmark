import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { describe, expect, it, vi } from "vitest";
import { Overview } from "./Overview";

describe("Documents overview", () => {
  it("the Review card opens the document review queue, not the last-used review view", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("[]", { status: 200 })));
    const onNavigate = vi.fn();
    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <Overview active onNavigate={onNavigate} />
      </SWRConfig>,
    );
    const reviewCard = screen.getAllByText("Review")[0].closest("div, li, article, section") as HTMLElement;
    const open = reviewCard.querySelector("button, a") ?? screen.getAllByRole("button", { name: /Review/ })[0];
    await userEvent.click(open as HTMLElement);
    expect(onNavigate).toHaveBeenCalledWith("review", "documents");
    vi.unstubAllGlobals();
  });
});
