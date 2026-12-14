import { AdbiError, raiseStreamError } from "./errors.js";

export const DONE: unique symbol = Symbol("done");

/**
 * Incremental SSE decoder: feed raw text chunks, get JSON payloads back.
 * Comment lines (`: keepalive`) are ignored; `data: [DONE]` yields `DONE`.
 */
export class SSEDecoder {
  private buffer = "";
  private data: string[] = [];
  private pending: unknown;

  /** Throw an error frame held back so the events before it were delivered first. */
  raisePending(): void {
    if (this.pending === undefined) return;
    const error = this.pending;
    this.pending = undefined;
    throw error;
  }

  feed(chunk: string): Array<unknown | typeof DONE> {
    this.raisePending();
    this.buffer += chunk;
    const out: Array<unknown | typeof DONE> = [];
    let newline: number;
    while ((newline = this.buffer.search(/\r\n|\r|\n/)) !== -1) {
      const line = this.buffer.slice(0, newline);
      const width = this.buffer.startsWith("\r\n", newline) ? 2 : 1;
      // A lone trailing "\r" may be the first half of "\r\n": wait for more.
      if (width === 1 && this.buffer[newline] === "\r" && newline === this.buffer.length - 1) break;
      this.buffer = this.buffer.slice(newline + width);
      let event: unknown | typeof DONE | undefined;
      try {
        event = this.line(line);
      } catch (error) {
        if (out.length === 0) throw error;
        this.pending = error;
        return out;
      }
      if (event !== undefined) out.push(event);
    }
    return out;
  }

  /** Flush whatever is left when the stream ends without a blank line. */
  close(): Array<unknown | typeof DONE> {
    if (this.pending !== undefined) return [];
    const out: Array<unknown | typeof DONE> = [];
    if (this.buffer) {
      const event = this.line(this.buffer.replace(/\r$/, ""));
      this.buffer = "";
      if (event !== undefined) out.push(event);
    }
    const tail = this.flush();
    if (tail !== undefined) out.push(tail);
    return out;
  }

  private line(line: string): unknown | typeof DONE | undefined {
    if (line === "") return this.flush();
    if (line.startsWith(":")) return undefined;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    if (field === "data") {
      const value = colon === -1 ? "" : line.slice(colon + 1);
      this.data.push(value.startsWith(" ") ? value.slice(1) : value);
    }
    return undefined;
  }

  private flush(): unknown | typeof DONE | undefined {
    if (this.data.length === 0) return undefined;
    const raw = this.data.join("\n");
    this.data = [];
    if (raw.trim() === "[DONE]") return DONE;
    let event: unknown;
    try {
      event = JSON.parse(raw);
    } catch {
      throw new AdbiError(`malformed stream event: ${raw.slice(0, 200)}`);
    }
    raiseStreamError(event);
    return event;
  }
}
