import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Home } from "./Home";

const PRODUCTS_BODY = [
  { id: "inference", name: "Inference", tagline: "", api_prefix: "/v1" },
  { id: "documents", name: "Document Intelligence", tagline: "", api_prefix: "/v1/documents" },
  { id: "security", name: "AI Security", tagline: "", api_prefix: "/v1/security" },
  { id: "workflows", name: "Workflows", tagline: "", api_prefix: "/v1/workflows" },
];

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function stubFetch(handler: (path: string) => Response) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => handler(String(input))),
  );
}

function renderHome(onNavigate = vi.fn()) {
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <Home onNavigate={onNavigate} />
    </SWRConfig>,
  );
  return onNavigate;
}

afterEach(() => vi.unstubAllGlobals());

describe("Home", () => {
  it("renders the four products with live status", async () => {
    stubFetch((path) => {
      if (path.includes("/v1/platform/products")) return json(PRODUCTS_BODY);
      if (path.includes("/v1/serving/nodes")) return json({ nodes: [{ node_id: "n1", reporting: true }], observed_available: true });
      if (path.includes("/v1/studio/usage")) return json({ window: "24h", deployments: [{ deployment: "lfm2.5-350m", requests: 42 }] });
      return json([{ spec: { name: "lfm2.5-350m" }, state: "ready", endpoint: "http://127.0.0.1:8081" }]);
    });
    renderHome();
    for (const id of ["inference", "documents", "security", "workflows"]) {
      expect(screen.getByTestId(`product-${id}`)).toBeInTheDocument();
    }
    expect(await screen.findByText("1 live deployment · 1/1 nodes online")).toBeInTheDocument();
    expect(screen.getAllByText("Ready")).toHaveLength(3);
    expect(screen.getByText("42")).toBeInTheDocument();
  });

  it("a quick start navigates to its section and view", async () => {
    stubFetch(() => json([]));
    const onNavigate = renderHome();
    await userEvent.click(screen.getByRole("button", { name: /Detect PII/ }));
    expect(onNavigate).toHaveBeenCalledWith("security", "pii");
    await userEvent.click(screen.getByRole("button", { name: /Parse a PDF/ }));
    expect(onNavigate).toHaveBeenCalledWith("documents", "parse");
  });

  it("still renders when the stats endpoints fail", async () => {
    stubFetch((path) => {
      if (path.includes("/v1/platform/products")) return json(PRODUCTS_BODY);
      return json({ detail: "boom" }, 500);
    });
    renderHome();
    await waitFor(() => expect(screen.getAllByText("Ready")).toHaveLength(3));
    expect(screen.getByText("Status unavailable")).toBeInTheDocument();
    expect(screen.getAllByText("Not available")).toHaveLength(3);
    expect(screen.getAllByText("—")).toHaveLength(3);
  });

  it("an unavailable fleet observation is not reported as zero nodes", async () => {
    stubFetch((path) => {
      if (path.includes("/v1/platform/products")) return json(PRODUCTS_BODY);
      if (path.includes("/v1/serving/nodes")) return json({ nodes: [], observed_available: false });
      if (path.includes("/v1/studio/usage")) return json({ window: "24h", deployments: [] });
      return json([{ spec: { name: "lfm2.5-350m" }, state: "ready", endpoint: "http://127.0.0.1:8081" }]);
    });
    renderHome();
    await waitFor(() => expect(screen.getAllByText("Ready")).toHaveLength(3));
    expect(screen.queryByText(/0\/0/)).not.toBeInTheDocument();
  });
});
