import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { VoicePanel } from "@/components/VoicePanel";
import * as api from "@/lib/api";
import type { DeploymentRecord } from "@/lib/api";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return { ...actual, speak: vi.fn() };
});

function deployment(name: string): DeploymentRecord {
  return {
    spec: { name, launch: { runtime: "llama_cpp", model: `${name}.gguf` } },
    state: "ready",
    endpoint: "http://127.0.0.1:8081",
  };
}

const VOICE = deployment("lfm3-audio-2b-a1");
const CHAT = deployment("lfm2.5-350m-b2");
const voiceNames = new Set(["lfm3-audio-2b-a1"]);

describe("VoicePanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    URL.createObjectURL = vi.fn(() => "blob:speech");
    URL.revokeObjectURL = vi.fn();
  });

  it("says what to deploy when no voice model is running", () => {
    render(<VoicePanel deployments={[CHAT]} voiceNames={voiceNames} />);
    expect(screen.getByText(/No voice model deployed yet/)).toBeInTheDocument();
  });

  it("speaks the text with the chosen voice and language and plays it", async () => {
    vi.mocked(api.speak).mockResolvedValue(new Blob([new Uint8Array([82, 73, 70, 70])]));
    const user = userEvent.setup();
    render(<VoicePanel deployments={[VOICE, CHAT]} voiceNames={voiceNames} />);

    expect(screen.queryByRole("option", { name: CHAT.spec!.name })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Voice"), "male");
    await user.selectOptions(screen.getByLabelText("Language"), "nl");
    await user.type(screen.getByLabelText("Text"), "Waar is het station?");
    await user.click(screen.getByRole("button", { name: /Speak/ }));

    await waitFor(() => expect(screen.getByTestId("speech-audio")).toHaveAttribute("src", "blob:speech"));
    expect(api.speak).toHaveBeenCalledWith("lfm3-audio-2b-a1", "Waar is het station?", {
      voice: "male",
      language: "nl",
    });
  });

  it("shows the model's refusal", async () => {
    vi.mocked(api.speak).mockRejectedValue(new api.ApiError(400, "unknown voice"));
    const user = userEvent.setup();
    render(<VoicePanel deployments={[VOICE]} voiceNames={voiceNames} />);

    await user.type(screen.getByLabelText("Text"), "Bonjour");
    await user.click(screen.getByRole("button", { name: /Speak/ }));

    expect(await screen.findByText("unknown voice")).toBeInTheDocument();
  });
});
