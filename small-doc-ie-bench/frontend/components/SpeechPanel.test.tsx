import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SpeechPanel } from "@/components/SpeechPanel";
import * as api from "@/lib/api";
import type { DeploymentRecord } from "@/lib/api";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return { ...actual, transcribe: vi.fn() };
});

function deployment(name: string): DeploymentRecord {
  return {
    spec: { name, launch: { runtime: "llama_cpp", model: `${name}.gguf` } },
    state: "ready",
    endpoint: "http://127.0.0.1:8081",
  };
}

const SPEECH_NAME = "cohere-transcribe-nano-a1b2c3";
const SPEECH = deployment(SPEECH_NAME);
const CHAT = deployment("lfm2.5-350m-d4e5f6");
const speechNames = new Set(["cohere-transcribe-nano-a1b2c3"]);

describe("SpeechPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    URL.createObjectURL = vi.fn(() => "blob:clip");
    URL.revokeObjectURL = vi.fn();
  });

  it("offers only speech deployments", () => {
    render(<SpeechPanel deployments={[SPEECH, CHAT]} transcriptionNames={speechNames} />);

    expect(screen.getByRole("option", { name: SPEECH_NAME })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: CHAT.spec!.name })).not.toBeInTheDocument();
  });

  it("hands a transcript to Chat", async () => {
    vi.mocked(api.transcribe).mockResolvedValue({ text: "Waar is het station?" });
    const onSendToChat = vi.fn();
    const user = userEvent.setup();
    render(
      <SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} onSendToChat={onSendToChat} />,
    );

    const file = new File([new Uint8Array([82, 73, 70, 70])], "vraag.wav", { type: "audio/wav" });
    await user.upload(screen.getByLabelText("Audio file"), file);
    await user.click(screen.getByRole("button", { name: /Transcribe/ }));
    await user.click(await screen.findByRole("button", { name: /Send to Chat/ }));

    expect(onSendToChat).toHaveBeenCalledWith("Waar is het station?");
  });

  it("says how to get a speech model when none is deployed", () => {
    render(<SpeechPanel deployments={[CHAT]} transcriptionNames={speechNames} />);

    expect(screen.getByText("No speech model deployed yet.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Transcribe/ })).toBeDisabled();
  });

  it("sends an uploaded file with the chosen language and shows the transcript", async () => {
    vi.mocked(api.transcribe).mockResolvedValue({ text: "Bonjour, une table pour deux." });
    const user = userEvent.setup();
    render(<SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} />);

    await user.selectOptions(screen.getByRole("combobox", { name: /Language/ }), "fr");
    const file = new File([new Uint8Array([82, 73, 70, 70])], "question.wav", { type: "audio/wav" });
    await user.upload(screen.getByLabelText("Audio file"), file);
    await user.click(screen.getByRole("button", { name: /Transcribe/ }));

    await waitFor(() =>
      expect(screen.getByTestId("transcript")).toHaveTextContent("Bonjour, une table pour deux."),
    );
    expect(api.transcribe).toHaveBeenCalledWith(SPEECH_NAME, file, "question.wav", "fr");
  });

  it("waits for a cold model instead of failing", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(api.transcribe)
      .mockRejectedValueOnce(new api.ModelLoading(SPEECH_NAME, 2))
      .mockResolvedValueOnce({ text: "Hallo" });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} />);

    await user.upload(
      screen.getByLabelText("Audio file"),
      new File([new Uint8Array([1])], "q.mp3", { type: "audio/mpeg" }),
    );
    await user.click(screen.getByRole("button", { name: /Transcribe/ }));
    await waitFor(() => expect(screen.getByText(/is starting/)).toBeInTheDocument());
    await vi.advanceTimersByTimeAsync(2500);

    await waitFor(() => expect(screen.getByTestId("transcript")).toHaveTextContent("Hallo"));
    expect(api.transcribe).toHaveBeenCalledTimes(2);
    vi.useRealTimers();
  });
});

describe("recordingFilename", () => {
  it("matches the suffix to what the browser recorded", () => {
    expect(api.recordingFilename("audio/webm;codecs=opus")).toBe("recording.webm");
    expect(api.recordingFilename("audio/mp4")).toBe("recording.m4a");
    expect(api.recordingFilename("audio/ogg;codecs=opus")).toBe("recording.ogg");
  });
});

describe("microphone", () => {
  function fakeMic() {
    const stop = vi.fn();
    const stream = { getTracks: () => [{ stop }] } as unknown as MediaStream;
    let resolve!: (s: MediaStream) => void;
    const getUserMedia = vi.fn(() => new Promise<MediaStream>((r) => (resolve = r)));
    Object.defineProperty(navigator, "mediaDevices", { value: { getUserMedia }, configurable: true });
    class Recorder {
      mimeType = "audio/webm";
      ondataavailable: ((e: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      start = vi.fn();
      stop = vi.fn(() => this.onstop?.());
      constructor(public stream: MediaStream) {}
    }
    vi.stubGlobal("MediaRecorder", Recorder);
    return { stop, stream, getUserMedia, grant: () => resolve(stream) };
  }

  it("asks for the microphone once even when Record is clicked twice", async () => {
    const mic = fakeMic();
    const user = userEvent.setup();
    render(<SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} />);

    const record = screen.getByRole("button", { name: /Record/ });
    await user.click(record);
    await user.click(record);
    mic.grant();

    await waitFor(() => expect(screen.getByRole("button", { name: /Stop recording/ })).toBeInTheDocument());
    expect(mic.getUserMedia).toHaveBeenCalledTimes(1);
  });

  it("closes the microphone when the panel is hidden", async () => {
    const mic = fakeMic();
    const user = userEvent.setup();
    const { rerender } = render(<SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} />);
    await user.click(screen.getByRole("button", { name: /Record/ }));
    mic.grant();
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop recording/ })).toBeInTheDocument());

    rerender(<SpeechPanel active={false} deployments={[SPEECH]} transcriptionNames={speechNames} />);

    await waitFor(() => expect(mic.stop).toHaveBeenCalled());
  });

  it("drops a microphone granted after the panel was hidden", async () => {
    const mic = fakeMic();
    const user = userEvent.setup();
    const { rerender } = render(<SpeechPanel deployments={[SPEECH]} transcriptionNames={speechNames} />);
    await user.click(screen.getByRole("button", { name: /Record/ }));
    rerender(<SpeechPanel active={false} deployments={[SPEECH]} transcriptionNames={speechNames} />);

    mic.grant();

    await waitFor(() => expect(mic.stop).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: /Stop recording/ })).not.toBeInTheDocument();
  });
});
