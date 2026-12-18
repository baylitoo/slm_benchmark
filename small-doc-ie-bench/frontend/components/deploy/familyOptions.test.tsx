import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FamilyOptions } from "@/components/deploy/shared";
import type { ModelFamily } from "@/lib/api";

describe("FamilyOptions", () => {
  it("always flags a family that runs repo code", () => {
    const families = [
      { name: "encoder_vela", analyzer: true, decision: true, trust_remote_code: true },
      { name: "encoder_gliner", analyzer: true },
    ] as ModelFamily[];
    const { container } = render(
      <select aria-label="family">
        <FamilyOptions families={families} />
      </select>,
    );
    const label = (value: string) =>
      container.querySelector(`option[value="${value}"]`)?.textContent ?? "";
    expect(label("encoder_vela")).toContain("decision encoder · /v1/systemone · runs repo code");
    expect(label("encoder_gliner")).not.toContain("runs repo code");
  });
});
