import { describe, expect, it } from "vitest";
import {
  decisionDeploymentNames,
  deploymentModelType,
  remoteCodeDeploymentNames,
  type DeploymentRecord,
  type StoreEntry,
} from "@/lib/api";

const vela: DeploymentRecord = {
  spec: { name: "vela3.1-pico-150m", launch: { runtime: "encoder", model: "/store/vela/snapshot" } },
  state: "ready",
};
const gliner: DeploymentRecord = {
  spec: { name: "gliner-pii", launch: { runtime: "encoder", model: "/store/gliner/snapshot" } },
  state: "ready",
};
const store = [
  { name: "vela3.1-pico-150m", decision: true, analyzer: true, trust_remote_code: true },
  { name: "gliner-pii", analyzer: true },
] as StoreEntry[];

describe("decision encoders", () => {
  it("types a decision encoder as a decision model, not an analyzer", () => {
    const decision = decisionDeploymentNames(store);
    expect(deploymentModelType(vela, undefined, undefined, decision)).toBe("decision");
    expect(deploymentModelType(gliner, undefined, undefined, decision)).toBe("encoder");
  });

  it("names only the store entries that run repo code", () => {
    expect([...remoteCodeDeploymentNames(store)]).toEqual(["vela3.1-pico-150m"]);
  });
});
