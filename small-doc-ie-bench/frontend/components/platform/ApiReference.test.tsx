import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiReference } from "./ApiReference";

const DOC = {
  openapi: "3.1.0",
  paths: {
    "/v1/security/pii/detect": {
      post: { tags: ["AI Security"], summary: "Detect PII", responses: { "200": { description: "OK" } } },
    },
    "/v1/documents/chunk": {
      post: { tags: ["Document Intelligence"], summary: "Chunk text", responses: { "200": { description: "OK" } } },
    },
  },
};

function renderPage() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <ApiReference active />
    </SWRConfig>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("ApiReference", () => {
  it("shows a retryable error when the OpenAPI document cannot be fetched", async () => {
    const fetchMock = vi.fn().mockRejectedValueOnce(new TypeError("Failed to fetch"));
    fetchMock.mockResolvedValueOnce(new Response(JSON.stringify(DOC), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    renderPage();

    expect(await screen.findByText("Couldn't load the API description")).toBeInTheDocument();
    expect(screen.getByText("Failed to fetch")).toBeInTheDocument();

    await userEvent.setup().click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("region", { name: "Document Intelligence" })).toBeInTheDocument();
  });

  it("filters endpoints by search", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(DOC), { status: 200 })));
    renderPage();
    await screen.findAllByText("Chunk text");

    await userEvent.setup().type(screen.getByRole("searchbox"), "pii");
    const nav = screen.getByRole("navigation");
    expect(nav).toHaveTextContent("Detect PII");
    expect(nav).not.toHaveTextContent("Chunk text");
  });
});
