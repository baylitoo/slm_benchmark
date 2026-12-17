import { afterEach, describe, expect, it, vi } from "vitest";
import { ModelLoading } from "./core";
import { clock, isAudioFile, parseDocument } from "./documents_parse";

describe("audio parse helpers", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("tells audio from documents by suffix", () => {
    expect(isAudioFile(new File([], "call.webm"))).toBe(true);
    expect(isAudioFile(new File([], "memo.M4A"))).toBe(true);
    expect(isAudioFile(new File([], "scan.pdf"))).toBe(false);
    expect(isAudioFile(null)).toBe(false);
  });

  it("formats segment times", () => {
    expect(clock(0)).toBe("00:00");
    expect(clock(65.4)).toBe("01:05");
    expect(clock(null)).toBe("?");
  });

  it("raises ModelLoading on a 202 instead of returning it as a result", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ status: "loading", deployment: "nano-a1", eta_seconds: 3 }), {
          status: 202,
        }),
      ),
    );

    await expect(
      parseDocument(new File([new Uint8Array([1])], "call.wav"), { strategy: "transcribe", model: "nano-a1" }),
    ).rejects.toBeInstanceOf(ModelLoading);
  });

  it("sends the speech model with the file", async () => {
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) =>
      new Response(JSON.stringify({ pages: [] }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await parseDocument(new File([new Uint8Array([1])], "call.wav"), {
      strategy: "transcribe",
      model: "nano-a1",
      language: "nl",
    });

    const form = fetchMock.mock.calls[0][1].body as FormData;
    expect(form.get("model")).toBe("nano-a1");
    expect(form.get("language")).toBe("nl");
  });
});
