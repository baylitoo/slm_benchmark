import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { FileSearch, FileText, Scissors } from "lucide-react";
import { describe, expect, it, vi } from "vitest";
import { ProductOverview, curlExample, type ProductOverviewConfig } from "./ProductOverview";

vi.mock("@/lib/api/platform", () => ({
  listPlatformProducts: vi.fn(async () => [
    { id: "documents", name: "Document Intelligence", tagline: "", api_prefix: "/v1/documents" },
  ]),
}));

const CONFIG: ProductOverviewConfig = {
  productId: "documents",
  name: "Document Intelligence",
  valueProp: "Turn PDFs into text.",
  icon: FileText,
  primary: { label: "Parse a document", section: "documents", view: "parse" },
  secondary: { label: "Extract fields", section: "schemas" },
  capabilities: [
    { title: "Parse", description: "OCR or text layer.", icon: FileSearch, section: "documents", view: "parse" },
    { title: "Chunk", description: "Split for retrieval.", icon: Scissors, section: "documents", view: "chunk" },
  ],
  steps: [
    { title: "Send a document", description: "Upload." },
    { title: "Choose a strategy", description: "Pick." },
    { title: "Use the output", description: "Done." },
  ],
  api: {
    prefix: "/v1/documents",
    method: "POST",
    path: "/v1/documents/parse",
    description: "Parse a document.",
    args: [`-F "file=@invoice.pdf"`],
  },
};

describe("ProductOverview", () => {
  it("renders one card per capability and navigates from CTAs and cards", async () => {
    const onNavigate = vi.fn();
    render(<ProductOverview config={CONFIG} active onNavigate={onNavigate} />);

    expect(screen.getByRole("heading", { name: "Parse" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Chunk" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Parse a document" }));
    expect(onNavigate).toHaveBeenLastCalledWith("documents", "parse");

    fireEvent.click(screen.getByRole("button", { name: "Extract fields" }));
    expect(onNavigate).toHaveBeenLastCalledWith("schemas", undefined);

    fireEvent.click(screen.getByRole("button", { name: "Open Chunk" }));
    expect(onNavigate).toHaveBeenLastCalledWith("documents", "chunk");

    await waitFor(() => expect(screen.getByText("/v1/documents")).toBeInTheDocument());
  });

  it("builds a curl example with the API key header", () => {
    const curl = curlExample(CONFIG.api, "https://api.example.com");
    expect(curl).toContain(`curl -X POST "https://api.example.com/v1/documents/parse"`);
    expect(curl).toContain(`-H "X-API-Key: $ADBI_API_KEY"`);
    expect(curl).toContain(`-F "file=@invoice.pdf"`);
  });
});
