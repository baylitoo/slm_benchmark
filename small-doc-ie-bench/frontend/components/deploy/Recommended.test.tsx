import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Catalog } from "@/components/Catalog";
import { ToastProvider } from "@/components/Toast";
import * as api from "@/lib/api";
import type { CatalogCard } from "@/lib/api";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return { ...actual, searchCatalog: vi.fn() };
});

function card(id: string, overrides: Partial<CatalogCard> = {}): CatalogCard {
  return {
    id,
    downloads: 1200,
    downloads_all_time: null,
    likes: 10,
    trending_score: null,
    gated: false,
    tags: [],
    pipeline_tag: null,
    library_name: null,
    created_at: null,
    last_modified: null,
    license: "apache-2.0",
    architecture: null,
    params: null,
    param_label: null,
    size_est_bytes: null,
    verdict: "supported",
    family: "encoder_gliner",
    reason: "",
    runtime_note: null,
    prelim: false,
    fits_node: null,
    node_available_bytes: null,
    ...overrides,
  };
}

function renderCatalog() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <ToastProvider>
        <Catalog families={[]} existingStoreNames={[]} />
      </ToastProvider>
    </SWRConfig>,
  );
}

describe("Catalog recommendations", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("badges a curated model in Hub results", async () => {
    vi.mocked(api.searchCatalog).mockResolvedValue([
      card("urchade/gliner_multi_pii-v1"),
      card("someone/other-model"),
    ]);
    renderCatalog();
    const row = (await screen.findByText("urchade/gliner_multi_pii-v1")).closest("tr")!;
    expect(within(row).getByText("PII")).toBeTruthy();
    const other = screen.getByText("someone/other-model").closest("tr")!;
    expect(within(other).queryByText("PII")).toBeNull();
  });

  it("a use chip lists the curated models and lets classifiers be seeded", async () => {
    vi.mocked(api.searchCatalog).mockImplementation(async (params) =>
      params?.query === "protectai/deberta-v3-base-prompt-injection-v2"
        ? [card("protectai/deberta-v3-base-prompt-injection-v2", { family: "encoder_classifier" })]
        : [],
    );
    renderCatalog();
    await userEvent.click(screen.getByRole("button", { name: "Guardrails" }));

    const guard = (await screen.findByText("meta-llama/Llama-Prompt-Guard-2-86M")).closest("tr")!;
    expect(within(guard).getByText("gated")).toBeTruthy();
    expect(within(guard).getByText("llama4")).toBeTruthy();
    expect(within(guard).getByRole("button", { name: /Seed/ })).toHaveProperty("disabled", false);

    const gliner2 = screen.getByText("fastino/GLiNER2-Guardrails-PII-Multi").closest("tr")!;
    expect(within(gliner2).getByRole("button", { name: /Seed/ })).toHaveProperty("disabled", false);
    await waitFor(() =>
      expect(api.searchCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ query: "meta-llama/Llama-Prompt-Guard-2-22M", gguf_only: false }),
      ),
    );
  });

  it("keeps Seed off for page-image retrievers with no runtime", async () => {
    vi.mocked(api.searchCatalog).mockResolvedValue([]);
    renderCatalog();
    await userEvent.click(screen.getByRole("button", { name: "Embedding" }));

    const colqwen = (await screen.findByText("vidore/colqwen2.5-v0.2")).closest("tr")!;
    expect(within(colqwen).getByRole("button", { name: /Seed/ })).toHaveProperty("disabled", true);
    const colsmol = screen.getByText("vidore/colSmol-256M").closest("tr")!;
    expect(within(colsmol).getByRole("button", { name: /Seed/ })).toHaveProperty("disabled", true);
  });
});
