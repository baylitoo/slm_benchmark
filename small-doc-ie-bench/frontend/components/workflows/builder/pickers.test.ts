import { describe, expect, it } from "vitest";
import type { DeploymentRecord, ModelFamily, StoreEntry } from "@/lib/api";
import { modelPickers } from "./WorkflowCanvasEditor";

function deployment(name: string, model: string): DeploymentRecord {
  return { spec: { name, launch: { runtime: "llama_cpp", model, alias: model } } } as unknown as DeploymentRecord;
}

describe("modelPickers", () => {
  it("puts speech deployments in their own picker, out of the chat model list", () => {
    const families = [{ name: "transcription", transcription: true }, { name: "lfm3" }] as ModelFamily[];
    const store = [
      { name: "cohere-transcribe-nano", family: "transcription" },
      { name: "lfm3-1.7b", family: "lfm3" },
    ] as StoreEntry[];
    const deployments = [
      deployment("cohere-transcribe-nano-a1b2c3", "cohere-transcribe-nano"),
      deployment("lfm3-1.7b-63aac1", "lfm3-1.7b"),
    ];

    const pickers = modelPickers(deployments, store, families, ["nuextract3"]);

    expect(pickers.speech_model).toEqual(["cohere-transcribe-nano-a1b2c3"]);
    expect(pickers.model).toEqual(["lfm3-1.7b-63aac1", "nuextract3"]);
  });

  it("lists every deployment as a model while the families are still loading", () => {
    const pickers = modelPickers([deployment("lfm3-1.7b-63aac1", "lfm3-1.7b")], null, null, null);

    expect(pickers).toEqual({ model: ["lfm3-1.7b-63aac1"], speech_model: [] });
  });
});
