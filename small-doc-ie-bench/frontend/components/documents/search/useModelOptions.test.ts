import { describe, expect, it } from "vitest";

import type { DeploymentRecord } from "@/lib/api";
import { searchModelOptions } from "./useModelOptions";

function record(name: string, group: string, runtime = "llamacpp"): DeploymentRecord {
  return {
    spec: { name, launch: { runtime } },
    replica_group: group,
    node_id: "rocky-llm",
    state: "ready",
    endpoint: "http://rocky-llm:8090/v1",
  } as DeploymentRecord;
}

describe("searchModelOptions", () => {
  it("types scaled replicas by their catalog group, not their minted name", () => {
    const options = searchModelOptions(
      [
        record("nomic-embed-text-k2f9", "nomic-embed-text"),
        record("nomic-embed-text-2", "nomic-embed-text"),
        record("bge-reranker-v2-m3-x7", "bge-reranker-v2-m3"),
        record("lfm2.5-350m", "lfm2.5-350m"),
      ],
      [
        { name: "nomic-embed-text", family: "embedding" },
        { name: "bge-reranker-v2-m3", family: "reranker" },
        { name: "lfm2.5-350m", family: "lfm2" },
      ],
      [
        { name: "embedding", embedding: true },
        { name: "reranker", reranker: true },
        { name: "lfm2" },
      ],
    );
    expect(options.embedding.map((o) => o.value)).toContain("store:nomic-embed-text");
    expect(options.reranker.map((o) => o.value)).toContain("bge-reranker-v2-m3");
    expect(options.chat.map((o) => o.value)).toEqual(["lfm2.5-350m"]);
  });
});
