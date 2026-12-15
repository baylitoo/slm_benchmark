"use client";

import { useEffect, useState } from "react";
import { Play, Square, Timer } from "lucide-react";
import { Alert, Badge, Button, Card, EmptyState, Field, Select, TextInput } from "../ui";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import {
  cancelLatencyBenchmark,
  getLatencyBenchmark,
  startLatencyBenchmark,
  type BenchmarkCell,
  type BenchmarkConfiguration,
  type BenchmarkRun,
  type GatewayTiming,
  type LatencyLine,
  type Upstream,
} from "@/lib/api/security_gateway";

type Translate = (key: string) => string;

const PRESETS = [8_000, 32_000, 128_000, 200_000, 1_000_000];
const POLL_MS = 1500;
const CHART_SERIES = 6;

/** Stroke per series: token colours repeat, the dash pattern is what tells lines apart. */
const SERIES = [
  { color: "text-accent", dash: undefined },
  { color: "text-foreground", dash: "7 4" },
  { color: "text-muted-foreground", dash: "2 4" },
  { color: "text-accent", dash: "11 3 2 3" },
  { color: "text-foreground", dash: "1 5" },
  { color: "text-muted-foreground", dash: "14 4" },
];

/** Added latency the fit predicts for a context of `tokens`; never below zero. */
export function estimateMs(line: LatencyLine | null | undefined, tokens: number): number | null {
  if (!line || !Number.isFinite(tokens) || tokens <= 0) return null;
  return Math.max(0, line.intercept_ms + (line.slope_ms_per_1k * tokens) / 1000);
}

export function formatTokens(tokens: number): string {
  if (tokens >= 1_000_000) return `${+(tokens / 1_000_000).toFixed(1)}M`;
  if (tokens >= 1_000) return `${+(tokens / 1_000).toFixed(1)}k`;
  return String(tokens);
}

export function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 100) return `${Math.round(ms)} ms`;
  return `${+ms.toFixed(ms >= 10 ? 1 : 2)} ms`;
}

/** Position of `value` on a log axis spanning [min, max] mapped to [0, 1]. */
export function logPosition(value: number, min: number, max: number): number {
  if (max <= min) return 0.5;
  return (Math.log10(value) - Math.log10(min)) / (Math.log10(max) - Math.log10(min));
}

export function configLabel(config: BenchmarkConfiguration, t: Translate): string {
  const analyzer = config.guard_model
    ? t("Rules + {model}").replace("{model}", config.guard_model)
    : t("Rules only");
  if (config.guardrails === "heuristics") return `${analyzer} · ${t("guardrails")}`;
  if (config.classifier) {
    return `${analyzer} · ${t("classifier {model}").replace("{model}", config.classifier)}`;
  }
  return analyzer;
}

function measured(config: BenchmarkConfiguration): BenchmarkCell[] {
  return config.results.filter((r) => r.status === "measured");
}

/** Gateway overhead against the provider round trip for one request. */
export function TimingBar({ timing }: { timing: GatewayTiming }) {
  const { t } = useI18n();
  const sum = timing.overhead + timing.upstream;
  const share = sum > 0 ? (timing.overhead / sum) * 100 : 100;
  return (
    <div className="mt-3" data-testid="gw-timing">
      <div className="flex h-2 gap-0.5" aria-hidden>
        <div className="rounded-sm bg-accent" style={{ width: `${Math.max(share, 1)}%` }} />
        {timing.upstream > 0 && <div className="flex-1 rounded-sm bg-muted-foreground/40" />}
      </div>
      <p className="mt-1.5 text-xs text-muted-foreground">
        <span className="font-medium text-foreground">
          {t("Gateway")} {formatMs(timing.overhead)}
        </span>{" "}
        ({t("masking")} {formatMs(timing.mask)}, {t("guardrails")} {formatMs(timing.guardrails)},{" "}
        {t("restore")} {formatMs(timing.restore)}
        {(timing.other ?? 0) + timing.policy >= 0.5 &&
          `, ${t("policy and routing")} ${formatMs((timing.other ?? 0) + timing.policy)}`}
        )
        {timing.upstream > 0 && (
          <>
            {" · "}
            {t("Provider")} {formatMs(timing.upstream)}
          </>
        )}
      </p>
    </div>
  );
}

function LatencyChart({ configs }: { configs: BenchmarkConfiguration[] }) {
  const { t } = useI18n();
  const plottable = configs.filter((c) => measured(c).length > 0);
  const series = plottable.slice(0, CHART_SERIES);
  const points = series.flatMap(measured);
  if (points.length === 0) return null;
  const width = 640;
  const height = 260;
  const pad = { left: 56, right: 16, top: 12, bottom: 36 };
  const xs = points.map((p) => p.tokens ?? p.target_tokens);
  const min = Math.min(...xs);
  const max = Math.max(...xs);
  const top = Math.max(...points.map((p) => p.p50_ms ?? 0), 0.001);
  const x = (tokens: number) =>
    pad.left + logPosition(tokens, min, max) * (width - pad.left - pad.right);
  const y = (ms: number) => height - pad.bottom - (ms / top) * (height - pad.top - pad.bottom);
  const ticks = [...new Set(xs)].sort((a, b) => a - b);

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full max-w-3xl"
        role="img"
        aria-label={t("Added latency (p50) by context length, one line per configuration")}
      >
        {[0, 0.5, 1].map((f) => (
          <g key={f} className="text-muted-foreground">
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={y(top * f)}
              y2={y(top * f)}
              className="stroke-border"
            />
            <text x={pad.left - 8} y={y(top * f) + 4} textAnchor="end" fontSize="11" fill="currentColor">
              {formatMs(top * f)}
            </text>
          </g>
        ))}
        {ticks.map((tokens) => (
          <text
            key={tokens}
            x={x(tokens)}
            y={height - pad.bottom + 16}
            textAnchor="middle"
            fontSize="11"
            className="fill-muted-foreground"
          >
            {formatTokens(tokens)}
          </text>
        ))}
        <text
          x={(pad.left + width - pad.right) / 2}
          y={height - 4}
          textAnchor="middle"
          fontSize="11"
          className="fill-muted-foreground"
        >
          {t("Context length (tokens, log scale)")}
        </text>
        {series.map((config, index) => {
          const style = SERIES[index];
          const rows = measured(config);
          const path = rows
            .map((r, i) => `${i ? "L" : "M"}${x(r.tokens ?? r.target_tokens)},${y(r.p50_ms ?? 0)}`)
            .join(" ");
          return (
            <g key={config.id} className={style.color}>
              <path
                d={path}
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeDasharray={style.dash}
              />
              {rows.map((r) => (
                <g key={r.target_tokens}>
                  <circle
                    cx={x(r.tokens ?? r.target_tokens)}
                    cy={y(r.p50_ms ?? 0)}
                    r="4"
                    fill="currentColor"
                    strokeWidth="2"
                    className="stroke-card"
                  />
                  <circle
                    cx={x(r.tokens ?? r.target_tokens)}
                    cy={y(r.p50_ms ?? 0)}
                    r="12"
                    fill="transparent"
                  >
                    <title>
                      {`${configLabel(config, t)} — ${formatTokens(r.tokens ?? r.target_tokens)}: p50 ${formatMs(r.p50_ms ?? 0)}, p95 ${formatMs(r.p95_ms ?? 0)}`}
                    </title>
                  </circle>
                </g>
              ))}
            </g>
          );
        })}
      </svg>
      <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1.5">
        {series.map((config, index) => (
          <li key={config.id} className="flex items-center gap-2 text-xs text-foreground">
            <svg width="32" height="8" aria-hidden className={SERIES[index].color}>
              <line
                x1="0"
                x2="32"
                y1="4"
                y2="4"
                stroke="currentColor"
                strokeWidth="2"
                strokeDasharray={SERIES[index].dash}
              />
            </svg>
            {configLabel(config, t)}
          </li>
        ))}
      </ul>
      {plottable.length > series.length && (
        <p className="mt-2 text-xs text-muted-foreground">
          {t("The chart shows the first {n} configurations; the table lists all of them.").replace(
            "{n}",
            String(series.length),
          )}
        </p>
      )}
    </div>
  );
}

function ResultsTable({ run }: { run: BenchmarkRun }) {
  const { t } = useI18n();
  const configs = run.configurations ?? [];
  const sizes = run.sizes ?? [];
  return (
    <div className="scroll-thin overflow-x-auto">
      <table className="w-full text-sm" data-testid="gw-latency-table">
        <thead>
          <tr className="border-b border-border text-left text-xs text-muted-foreground">
            <th className="px-3 py-2 font-medium">{t("Context length")}</th>
            {configs.map((c) => (
              <th key={c.id} className="px-3 py-2 font-medium">
                {configLabel(c, t)}
                <span className="block font-normal">p50 / p95</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sizes.map((size) => (
            <tr key={size} className="border-b border-border">
              <td className="px-3 py-2 font-medium text-foreground">
                {formatTokens(size)} <span className="font-normal text-muted-foreground">{t("tokens")}</span>
              </td>
              {configs.map((c) => {
                const cell = c.results.find((r) => r.target_tokens === size);
                if (!cell || cell.status !== "measured") {
                  return (
                    <td key={c.id} className="px-3 py-2 text-xs text-muted-foreground">
                      {t("Not measured")}
                      {cell?.reason && <span className="block">{t(cell.reason)}</span>}
                    </td>
                  );
                }
                return (
                  <td key={c.id} className="px-3 py-2 font-mono text-xs text-foreground">
                    {formatMs(cell.p50_ms ?? 0)} / {formatMs(cell.p95_ms ?? 0)}
                    <span className="block font-sans text-muted-foreground">
                      {t("{n} values masked").replace("{n}", String(cell.spans ?? 0))}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
          <tr>
            <td className="px-3 py-2 text-xs text-muted-foreground">{t("Per 1k tokens (fit)")}</td>
            {configs.map((c) => (
              <td key={c.id} className="px-3 py-2 font-mono text-xs text-foreground">
                {c.fit?.p50 ? formatMs(c.fit.p50.slope_ms_per_1k) : "—"}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function Calculator({ run, upstreams }: { run: BenchmarkRun; upstreams: Upstream[] }) {
  const { t } = useI18n();
  const configs = (run.configurations ?? []).filter((c) => c.fit?.p50);
  const [upstreamChoice, setUpstream] = useState("");
  const [modelChoice, setModel] = useState("");
  const [configChoice, setConfig] = useState("");
  const [tokensText, setTokens] = useState("32000");

  const upstream = upstreams.find((u) => u.name === upstreamChoice) ?? upstreams[0];
  const listed = (upstream?.allowed_models ?? []).filter((m) => !m.includes("*"));
  const model = modelChoice.trim() || upstream?.default_model || listed[0] || "";
  const config = configs.find((c) => c.id === configChoice) ?? configs[0];
  const tokens = Number(tokensText.replace(/[\s,_]/g, ""));
  const p50 = estimateMs(config?.fit?.p50, tokens);
  const p95 = estimateMs(config?.fit?.p95, tokens);
  const extrapolated = config?.fit ? tokens > config.fit.max_tokens : false;

  if (!config) return null;
  return (
    <Card
      title="Estimate for your model"
      subtitle="The added latency depends on the context length and the analyzers, not on the provider's speed."
    >
      <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-4">
        <Field label="Upstream" htmlFor="gw-lat-upstream">
          <Select
            id="gw-lat-upstream"
            value={upstream?.name ?? ""}
            disabled={upstreams.length === 0}
            onChange={(e) => {
              setUpstream(e.target.value);
              setModel("");
            }}
          >
            {upstreams.length === 0 && <option value="">{t("No upstreams yet")}</option>}
            {upstreams.map((u) => (
              <option key={u.name} value={u.name}>
                {u.name}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Model" htmlFor="gw-lat-model">
          {listed.length > 1 ? (
            <Select id="gw-lat-model" value={model} onChange={(e) => setModel(e.target.value)}>
              {listed.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </Select>
          ) : (
            <TextInput
              id="gw-lat-model"
              value={modelChoice}
              placeholder={upstream?.default_model ?? listed[0] ?? "gpt-4.1-mini"}
              onChange={(e) => setModel(e.target.value)}
            />
          )}
        </Field>
        <Field label="Analyzers" htmlFor="gw-lat-config">
          <Select id="gw-lat-config" value={config.id} onChange={(e) => setConfig(e.target.value)}>
            {configs.map((c) => (
              <option key={c.id} value={c.id}>
                {configLabel(c, t)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Context window (tokens)" htmlFor="gw-lat-tokens">
          <TextInput
            id="gw-lat-tokens"
            inputMode="numeric"
            value={tokensText}
            onChange={(e) => setTokens(e.target.value)}
          />
        </Field>
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {PRESETS.map((preset) => (
          <Button
            key={preset}
            size="sm"
            variant={tokens === preset ? "primary" : "secondary"}
            onClick={() => setTokens(String(preset))}
          >
            {formatTokens(preset)}
          </Button>
        ))}
      </div>
      <div className="mt-4 border-t border-border pt-3" data-testid="gw-latency-estimate">
        {p50 === null ? (
          <p className="text-sm text-muted-foreground">{t("Enter a context window in tokens.")}</p>
        ) : (
          <>
            <p className="text-sm text-foreground">
              {t("Estimated added latency per request:")}{" "}
              <span className="text-base font-semibold">{formatMs(p50)}</span>
              {p95 !== null && (
                <span className="text-muted-foreground"> (p95 {formatMs(p95)})</span>
              )}
            </p>
            <p className="mt-1 text-xs text-muted-foreground">
              {t("For a full {tokens}-token context sent to {model} through {upstream}.")
                .replace("{tokens}", formatTokens(tokens))
                .replace("{model}", model || t("the selected model"))
                .replace("{upstream}", upstream?.name ?? t("the gateway"))}
            </p>
            {extrapolated && (
              <Badge tone="warn" className="mt-2">
                {t("Extrapolated: beyond the largest measured size ({tokens} tokens)").replace(
                  "{tokens}",
                  formatTokens(config.fit?.max_tokens ?? 0),
                )}
              </Badge>
            )}
            {!config.applies_to_chat && (
              <p className="mt-2 text-xs text-muted-foreground">
                {t("Classifier guardrails are not applied by the gateway chat route yet.")}
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  );
}

export function GatewayLatency({ active, upstreams }: { active: boolean; upstreams: Upstream[] }) {
  const { t } = useI18n();
  const overview = useAsync(active ? "security-gateway-latency" : "", getLatencyBenchmark);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const current = overview.data?.current ?? null;
  const latest = overview.data?.latest ?? null;
  const failed = overview.data?.failed ?? null;
  const reload = overview.reload;

  useEffect(() => {
    if (!current) return;
    const timer = window.setInterval(reload, POLL_MS);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current?.id]);

  async function act(action: () => Promise<unknown>) {
    setStarting(true);
    setError(null);
    try {
      await action();
      reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }

  const runButton = current ? (
    <div className="flex items-center gap-2">
      <span className="text-xs text-muted-foreground" data-testid="gw-latency-progress">
        {t("Running {done} of {total}")
          .replace("{done}", String(current.progress.done))
          .replace("{total}", String(current.progress.total || "…"))}
      </span>
      <Button
        variant="secondary"
        disabled={current.cancel_requested}
        onClick={() => void act(() => cancelLatencyBenchmark(current.id))}
      >
        <Square className="h-4 w-4" />
        {t("Cancel")}
      </Button>
    </div>
  ) : (
    <Button loading={starting} onClick={() => void act(startLatencyBenchmark)}>
      <Play className="h-4 w-4" />
      {t("Run benchmark")}
    </Button>
  );

  return (
    <div className="space-y-5">
      <Card
        title="Added latency by context length"
        subtitle="Time the gateway's guardrails, detection and masking, and restore add to a request on this server, measured on synthetic conversations without calling any provider. Tokens are estimated as characters / 4."
        actions={runButton}
      >
        <p className="mb-3 text-xs text-muted-foreground" data-testid="gw-latency-help">
          {t("On a live request, upstream is only the time spent waiting on the provider, downstream is the time a streaming client takes to read, and the gateway overhead is everything else (total - upstream - downstream).")}
        </p>
        {error && (
          <Alert tone="err" className="mb-3">
            {error}
          </Alert>
        )}
        {failed && !current && (
          <Alert tone="err" className="mb-3">
            {t("The last benchmark run failed ({error}).").replace(
              "{error}",
              failed.error ?? "error",
            )}
          </Alert>
        )}
        {overview.error && !overview.data ? (
          <Alert tone="err">
            {overview.error instanceof Error ? overview.error.message : String(overview.error)}
          </Alert>
        ) : !latest ? (
          <EmptyState
            title="No benchmark run on this server yet"
            description="Run the benchmark to measure what masking adds on this deployment."
            icon={<Timer className="h-4 w-4" />}
          />
        ) : (
          <>
            <p className="mb-3 text-xs text-muted-foreground" data-testid="gw-latency-last-run">
              {t("Last run:")}{" "}
              {latest.finished_at ? new Date(latest.finished_at).toLocaleString() : "—"}
              {latest.budget_exhausted && ` · ${t("stopped at the time budget")}`}
              {latest.cancelled && ` · ${t("cancelled")}`}
            </p>
            <ResultsTable run={latest} />
            <div className="mt-5">
              <LatencyChart configs={latest.configurations ?? []} />
            </div>
            {(latest.notes ?? []).map((note) => (
              <Alert key={note} tone="info" className="mt-3">
                {note}
              </Alert>
            ))}
          </>
        )}
      </Card>
      {latest && <Calculator run={latest} upstreams={upstreams} />}
    </div>
  );
}
