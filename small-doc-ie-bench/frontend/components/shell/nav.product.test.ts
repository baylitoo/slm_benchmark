import { describe, expect, it } from "vitest";
import { productForSection } from "./nav";

describe("productForSection", () => {
  it("keeps agent-run review under Inference and document review under Documents", () => {
    expect(productForSection("review", "agent-runs")).toBe("inference");
    expect(productForSection("review", "documents")).toBe("documents");
    expect(productForSection("review")).toBe("documents");
  });
});
