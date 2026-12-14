import { describe, expect, it } from "vitest";

import { StreamError, type ExtractStreamEvent } from "../src/index.js";
import { bodyJson, extraction, json, mockClient, sse } from "./helpers.js";

const resultFrame = `data: ${JSON.stringify({ type: "result", result: extraction })}\n\n`;

describe("extract.stream", () => {
  it("decodes frames split across chunks, skips keepalives, stops at [DONE]", async () => {
    const { client, calls } = mockClient(() =>
      sse([
        'data: {"type":"phase","phase":"processing"}\n\n: keep',
        'alive\n\ndata: {"type":"del',
        'ta","text":"{\\"invoice"}\r\n\r\n',
        'data: {"type":"reset"}\n\n',
        resultFrame.slice(0, 40),
        resultFrame.slice(40),
        "data: [DONE]\n\n",
        'data: {"type":"delta","text":"after done"}\n\n',
      ]),
    );

    const file = new Uint8Array([37, 80, 68, 70]); // "%PDF"
    const events: ExtractStreamEvent[] = [];
    for await (const event of client.extract.stream({ file, filename: "inv.pdf", deployment: "nuextract3" })) {
      events.push(event);
    }

    expect(events.map((e) => e.type)).toEqual(["phase", "delta", "reset", "result"]);
    expect(events[1]).toEqual({ type: "delta", text: '{"invoice' });
    const req = calls[0]!;
    expect(req.headers.get("Accept")).toBe("text/event-stream");
    expect(bodyJson(req)).toEqual({ content_b64: "JVBERg==", filename: "inv.pdf", deployment: "nuextract3" });
  });

  it("turns an error frame into a StreamError", async () => {
    const { client } = mockClient(() =>
      sse([
        'data: {"type":"phase","phase":"processing"}\n\n',
        'data: {"type":"error","error":{"message":"OCR failed","type":"extraction_error","code":"500"}}\n\n',
      ]),
    );
    const error = await client.extract.streamResult({ text: "x" }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(StreamError);
    expect((error as StreamError).message).toBe("OCR failed");
    expect((error as StreamError).code).toBe("500");
  });

  it("streamResult returns the result frame", async () => {
    const { client } = mockClient(() => sse([resultFrame, "data: [DONE]\n\n"]));
    const result = await client.extract.streamResult({ text: "Invoice INV-001", schema_name: "invoice" });
    expect(result.result).toEqual(extraction.result);
  });

  it("rejects a source that is both or neither file and text", async () => {
    const { client, calls } = mockClient(() => json({}));
    await expect(client.extract.streamResult({})).rejects.toThrow(/exactly one of 'file' or 'text'/);
    expect(calls).toHaveLength(0);
  });
});

describe("chat.completions stream", () => {
  it("yields chunks and cancels the body when the caller stops early", async () => {
    let cancelled = false;
    const chunk = (text: string) =>
      `data: ${JSON.stringify({ id: "c1", choices: [{ index: 0, delta: { content: text } }] })}\n\n`;
    const { client, calls } = mockClient(() =>
      sse([chunk("Hel"), chunk("lo"), chunk(" world"), "data: [DONE]\n\n"], () => {
        cancelled = true;
      }),
    );

    let text = "";
    const stream = client.chat.completions.create({
      model: "lfm2.5-350m",
      messages: [{ role: "user", content: "hi" }],
      stream: true,
    });
    for await (const part of stream) {
      text += String(part.choices[0]?.delta.content ?? "");
      if (text === "Hello") break;
    }

    expect(text).toBe("Hello");
    expect(cancelled).toBe(true);
    expect(bodyJson(calls[0]!)).toMatchObject({ model: "lfm2.5-350m", stream: true });
  });
});

describe("stream delivery", () => {
  it("delivers events before an error frame in the same chunk", async () => {
    const { client } = mockClient(() =>
      sse([
        'data: {"type":"delta","text":"{\\"inv"}\n\n' +
          'data: {"type":"error","error":{"message":"OCR failed"}}\n\n',
      ]),
    );
    const seen: string[] = [];
    const error = await (async () => {
      for await (const event of client.extract.stream({ text: "x" })) seen.push(event.type);
    })().catch((e: unknown) => e);
    expect(seen).toEqual(["delta"]);
    expect(error).toBeInstanceOf(StreamError);
  });

  it("does not time out while the consumer handles an event", async () => {
    const encoder = new TextEncoder();
    const frames = ['data: {"type":"delta","text":"a"}\n\n', 'data: {"type":"delta","text":"b"}\n\n'];
    const { client } = mockClient((req) => {
      let i = 0;
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          req.signal?.addEventListener("abort", () =>
            controller.error(new DOMException("aborted", "AbortError")),
          );
        },
        pull(controller) {
          if (i < frames.length) controller.enqueue(encoder.encode(frames[i++]));
          else controller.close();
        },
      });
      return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
    });
    const texts: string[] = [];
    for await (const event of client.extract.stream({ text: "x" }, { timeoutMs: 30 })) {
      if (event.type === "delta") texts.push(event.text);
      await new Promise((resolve) => setTimeout(resolve, 80));
    }
    expect(texts).toEqual(["a", "b"]);
  });
});
