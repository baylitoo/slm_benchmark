import { describe, expect, it } from "vitest";
import {
  deploymentModelType,
  transcriptionDeploymentNames,
  type DeploymentRecord,
  type ModelFamily,
  type StoreEntry,
} from "@/lib/api";

const families = [
  { name: "transcription", transcription: true },
  { name: "lfm3" },
] as ModelFamily[];
const store = [
  { name: "cohere-transcribe-nano", family: "transcription" },
  { name: "lfm3-1.7b", family: "lfm3" },
] as StoreEntry[];

function record(name: string): DeploymentRecord {
  return { spec: { name, launch: { runtime: "llama.cpp" } } } as unknown as DeploymentRecord;
}

describe("transcription deployments", () => {
  it("are named from the family flag and typed as speech, not chat", () => {
    const names = transcriptionDeploymentNames(store, families);

    expect([...names]).toEqual(["cohere-transcribe-nano"]);
    expect(deploymentModelType(record("cohere-transcribe-nano"), undefined, undefined, undefined, names)).toBe(
      "transcription",
    );
    expect(deploymentModelType(record("lfm3-1.7b"), undefined, undefined, undefined, names)).toBe("chat");
  });
});
