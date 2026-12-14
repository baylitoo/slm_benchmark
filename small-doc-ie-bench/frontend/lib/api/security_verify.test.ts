import { describe, expect, it } from "vitest";

import { partitionVerifierDeployments } from "./security_verify";
import type { DeploymentRecord } from "./serving";

function record(name: string, alias: string): DeploymentRecord {
  return {
    spec: { name, launch: { runtime: "llamacpp", alias } },
    replica_group: alias,
    state: "ready",
  } as DeploymentRecord;
}

describe("partitionVerifierDeployments", () => {
  it("types minted store deployments by their store identity", () => {
    const { rerankers, judges } = partitionVerifierDeployments(
      [record("bge-reranker-v2-m3-k2f9", "bge-reranker-v2-m3"), record("lfm2.5-350m-x7", "lfm2.5-350m")],
      [
        { name: "bge-reranker-v2-m3", family: "reranker", reranker: true },
        { name: "lfm2.5-350m", family: "lfm2" },
      ],
    );
    expect(rerankers.map((d) => d.spec?.name)).toEqual(["bge-reranker-v2-m3-k2f9"]);
    expect(judges.map((d) => d.spec?.name)).toEqual(["lfm2.5-350m-x7"]);
  });
});
