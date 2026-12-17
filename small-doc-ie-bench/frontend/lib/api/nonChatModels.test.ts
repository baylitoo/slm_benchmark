import { describe, expect, it } from "vitest";
import { withoutNonChatModels, type DeploymentRecord, type StoreEntry } from "@/lib/api";

const record = (name: string): DeploymentRecord => ({
  spec: { name, launch: { runtime: "llama_cpp", model: `${name}.gguf` } },
  state: "ready",
});

describe("withoutNonChatModels", () => {
  it("drops decision, speech-to-text and text-to-speech deployments", () => {
    const store = [
      { name: "laya-1", decision: true },
      { name: "cohere-transcribe-nano", transcription: true },
      { name: "lfm3-audio-2b", speech: true },
      { name: "lfm2.5-350m" },
    ] as StoreEntry[];
    const kept = withoutNonChatModels(
      ["laya-1", "cohere-transcribe-nano", "lfm3-audio-2b", "lfm2.5-350m"].map(record),
      store,
    );
    expect(kept.map((d) => d.spec?.name)).toEqual(["lfm2.5-350m"]);
  });
});
