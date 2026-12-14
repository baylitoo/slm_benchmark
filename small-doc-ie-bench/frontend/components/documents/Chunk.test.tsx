import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Chunk } from "./Chunk";
import * as chunkApi from "@/lib/api/documents_chunk";
import type { ChunkStrategy } from "@/lib/api/documents_chunk";

vi.mock("@/lib/api/documents_chunk", () => ({
  listChunkStrategies: vi.fn(),
  chunkDocument: vi.fn(),
}));

const STRATEGIES: ChunkStrategy[] = [
  {
    name: "markdown",
    label: "Markdown headings",
    description: "One chunk per heading, with its heading path as metadata.",
    needs_embeddings: false,
    params_schema: {
      properties: {
        unit: { type: "string", enum: ["chars", "tokens"], default: "chars" },
        max_size: { type: "integer", default: 2000, minimum: 1 },
      },
    },
  },
];

function renderChunk() {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <Chunk active />
    </SWRConfig>,
  );
}

describe("Chunk", () => {
  beforeEach(() => {
    vi.mocked(chunkApi.listChunkStrategies).mockResolvedValue(STRATEGIES);
    vi.mocked(chunkApi.chunkDocument).mockResolvedValue({
      chunks: [
        {
          id: "chunk-0001",
          text: "# Master Services Agreement",
          start: 0,
          end: 27,
          heading_path: ["Master Services Agreement"],
          tokens_estimate: 7,
        },
      ],
      stats: {
        strategy: "markdown",
        count: 1,
        input_chars: 27,
        total_chars: 27,
        min_chars: 27,
        max_chars: 27,
        mean_chars: 27,
        median_chars: 27,
        total_tokens_estimate: 7,
        histogram: [{ lo: 27, hi: 27, count: 1 }],
        elapsed_ms: 1.2,
      },
    });
  });

  it("chunks the sample with the strategy's default params and shows the cards", async () => {
    const user = userEvent.setup();
    renderChunk();

    await screen.findByDisplayValue("2000");
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));
    expect(screen.getByRole("menuitem", { name: /E-mail support/ })).toBeInTheDocument();
    await user.click(screen.getByRole("menuitem", { name: /Master services agreement/ }));
    await screen.findByDisplayValue(/# Master Services Agreement/);
    await user.click(screen.getByRole("button", { name: /Chunk document/ }));

    await waitFor(() => expect(chunkApi.chunkDocument).toHaveBeenCalled());
    const body = vi.mocked(chunkApi.chunkDocument).mock.calls[0][0];
    expect(body.strategy).toBe("markdown");
    expect(body.params).toEqual({ unit: "chars", max_size: 2000 });
    expect(body.markdown).toContain("# Master Services Agreement");
    expect(await screen.findByText("chunk-0001")).toBeInTheDocument();
    expect(screen.getAllByText("Master Services Agreement").length).toBeGreaterThan(0);
  });
});
