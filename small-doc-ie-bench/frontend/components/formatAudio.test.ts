import { describe, expect, it } from "vitest";
import { formatAudio } from "./Observability";

describe("formatAudio", () => {
  it("shows seconds, minutes and the real-time factor", () => {
    expect(formatAudio(42, 0.3)).toBe("42 s · 0.3× real time");
    expect(formatAudio(750, 0.31)).toBe("12.5 min · 0.31× real time");
    expect(formatAudio(90, null)).toBe("1.5 min");
  });

  it("shows a dash for a deployment with no audio", () => {
    expect(formatAudio(null, null)).toBe("—");
    expect(formatAudio(undefined)).toBe("—");
  });
});
