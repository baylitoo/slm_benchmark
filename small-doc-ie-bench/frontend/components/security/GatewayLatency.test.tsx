import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  GatewayLatency,
  TimingBar,
  estimateMs,
  logPosition,
} from "@/components/security/GatewayLatency";
import * as api from "@/lib/api/security_gateway";

vi.mock("@/lib/api/security_gateway", async (importOriginal) => {
  const actual = await importOriginal<typeof api>();
  return {
    ...actual,
    getLatencyBenchmark: vi.fn(),
    startLatencyBenchmark: vi.fn(),
    cancelLatencyBenchmark: vi.fn(),
  };
});

const UPSTREAM: api.Upstream = {
  id: "u1",
  name: "claude",
  kind: "anthropic",
  base_url: "https://api.anthropic.com/v1",
  default_model: "claude-opus-5-5",
  allowed_models: [],
  drop_unsupported_params: true,
  has_api_key: true,
  api_key_hint: "…1234",
  created_at: null,
  updated_at: null,
};

function cell(tokens: number, p50: number, p95: number): api.BenchmarkCell {
  return { target_tokens: tokens, status: "measured", tokens, p50_ms: p50, p95_ms: p95, spans: 12 };
}

/** Fixture figures, not measurements: 2 ms per 1k tokens, +5 ms with guardrails. */
const RUN: api.BenchmarkRun = {
  id: "r1",
  status: "completed",
  cancel_requested: false,
  progress: { done: 4, total: 4 },
  error: null,
  started_at: "2026-12-14T10:00:00Z",
  finished_at: "2026-12-14T10:00:20Z",
  sizes: [1000, 16000],
  notes: ["No encoder model is deployed on this server: rows that need one are omitted."],
  configurations: [
    {
      id: "rules|off",
      analyzer: "rules",
      guard_model: null,
      guardrails: "off",
      classifier: null,
      max_tokens: null,
      applies_to_chat: true,
      fit: {
        p50: { intercept_ms: 0, slope_ms_per_1k: 2 },
        p95: { intercept_ms: 1, slope_ms_per_1k: 3 },
        points: 2,
        max_tokens: 16000,
      },
      results: [cell(1000, 2, 4), cell(16000, 32, 49)],
    },
    {
      id: "rules|heuristics",
      analyzer: "rules",
      guard_model: null,
      guardrails: "heuristics",
      classifier: null,
      max_tokens: null,
      applies_to_chat: true,
      fit: {
        p50: { intercept_ms: 5, slope_ms_per_1k: 2 },
        p95: { intercept_ms: 6, slope_ms_per_1k: 3 },
        points: 1,
        max_tokens: 1000,
      },
      results: [
        cell(1000, 7, 9),
        { target_tokens: 16000, status: "not_measured", reason: "time budget reached" },
      ],
    },
  ],
};

function renderLatency() {
  return render(
    <SWRConfig value={{ provider: () => new Map() }}>
      <GatewayLatency active upstreams={[UPSTREAM]} />
    </SWRConfig>,
  );
}

describe("GatewayLatency", () => {
  beforeEach(() => {
    vi.mocked(api.getLatencyBenchmark).mockReset();
    vi.mocked(api.startLatencyBenchmark).mockReset();
  });

  it("shows an empty state with the run button until a benchmark exists", async () => {
    vi.mocked(api.getLatencyBenchmark).mockResolvedValue({ latest: null, current: null });
    vi.mocked(api.startLatencyBenchmark).mockResolvedValue({ run: { ...RUN, status: "running" } });
    const user = userEvent.setup();
    renderLatency();

    expect(await screen.findByText("No benchmark run on this server yet")).toBeTruthy();
    expect(screen.queryByTestId("gw-latency-table")).toBeNull();
    await user.click(screen.getByRole("button", { name: /Run benchmark/ }));
    await waitFor(() => expect(api.startLatencyBenchmark).toHaveBeenCalledTimes(1));
  });

  it("renders the table and estimates from the fit, flagging extrapolation", async () => {
    vi.mocked(api.getLatencyBenchmark).mockResolvedValue({ latest: RUN, current: null });
    const user = userEvent.setup();
    renderLatency();

    const table = await screen.findByTestId("gw-latency-table");
    const rows = within(table).getAllByRole("row");
    expect(rows[0].textContent).toContain("Rules only");
    expect(rows[0].textContent).toContain("Rules only · guardrails");
    expect(rows[1].textContent).toContain("1k");
    expect(rows[1].textContent).toContain("2 ms / 4 ms");
    expect(rows[2].textContent).toContain("32 ms / 49 ms");
    expect(rows[2].textContent).toContain("Not measured");
    expect(screen.getByRole("img").querySelectorAll("path").length).toBe(2);

    // Default 32k tokens on rules only: 0 + 2 * 32 = 64 ms, p95 1 + 3 * 32 = 97 ms.
    const estimate = screen.getByTestId("gw-latency-estimate");
    expect(estimate.textContent).toContain("64 ms");
    expect(estimate.textContent).toContain("p95 97 ms");
    expect(estimate.textContent).toContain("claude-opus-5-5");
    expect(estimate.textContent).toContain("Extrapolated");

    await user.click(screen.getByRole("button", { name: "8k" }));
    expect(estimate.textContent).toContain("16 ms");
    expect(estimate.textContent).not.toContain("Extrapolated");

    await user.selectOptions(screen.getByLabelText("Analyzers"), "rules|heuristics");
    expect(estimate.textContent).toContain("21 ms");
    expect(estimate.textContent).toContain("Extrapolated");
  });

  it("shows progress while a run is in flight", async () => {
    const current = { ...RUN, status: "running" as const, progress: { done: 1, total: 4 } };
    vi.mocked(api.getLatencyBenchmark).mockResolvedValue({ latest: null, current });
    renderLatency();
    expect((await screen.findByTestId("gw-latency-progress")).textContent).toBe("Running 1 of 4");
    expect(screen.queryByRole("button", { name: /Run benchmark/ })).toBeNull();
  });

  it("computes estimates and the log axis", () => {
    expect(estimateMs({ intercept_ms: 3, slope_ms_per_1k: 0.5 }, 200_000)).toBe(103);
    expect(estimateMs({ intercept_ms: -4, slope_ms_per_1k: 1 }, 1000)).toBe(0);
    expect(estimateMs(null, 1000)).toBeNull();
    expect(estimateMs({ intercept_ms: 3, slope_ms_per_1k: 0.5 }, Number.NaN)).toBeNull();
    expect(logPosition(1000, 1000, 100_000)).toBe(0);
    expect(logPosition(10_000, 1000, 100_000)).toBeCloseTo(0.5);
    expect(logPosition(100_000, 1000, 100_000)).toBeCloseTo(1);
  });

  it("splits a request's time between the gateway and the provider", () => {
    render(
      <TimingBar
        timing={{
          mask: 10,
          guardrails: 4,
          policy: 0,
          restore: 2,
          overhead: 16,
          upstream: 500,
          total: 516,
          input_chars: 40,
          input_tokens_estimate: 10,
        }}
      />,
    );
    const text = screen.getByTestId("gw-timing").textContent ?? "";
    expect(text).toContain("Gateway 16 ms");
    expect(text).toContain("Provider 500 ms");
  });
});
