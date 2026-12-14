import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RuleValueInput } from "./Evaluators";

describe("RuleValueInput", () => {
  it("shows the surviving rule's threshold when the row is reused for another rule", () => {
    const onChange = vi.fn();
    const { rerender } = render(
      <RuleValueInput
        label="Rule 1 value"
        rule={{ question: "q1", when: "score_below", value: 0.5 }}
        onChange={onChange}
      />,
    );
    expect(screen.getByLabelText("Rule 1 value")).toHaveValue("0.5");
    rerender(
      <RuleValueInput
        label="Rule 1 value"
        rule={{ question: "q1", when: "score_below", value: 0.9 }}
        onChange={onChange}
      />,
    );
    expect(screen.getByLabelText("Rule 1 value")).toHaveValue("0.9");
  });
});
