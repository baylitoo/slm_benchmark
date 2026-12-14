import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AnswerText } from "@/components/documents/search/AskPanel";

describe("AnswerText", () => {
  it("turns in-range [n] markers into citation buttons and leaves the rest as text", () => {
    const onCite = vi.fn();
    render(
      <AnswerText
        answer="Payment is due within 30 days [1][2]. See also [7]."
        sourceCount={2}
        onCite={onCite}
      />,
    );
    const buttons = screen.getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["1", "2"]);
    fireEvent.click(screen.getByRole("button", { name: "Show source 2" }));
    expect(onCite).toHaveBeenCalledWith(2);
    expect(screen.getByText(/See also \[7\]/)).toBeInTheDocument();
  });
});
