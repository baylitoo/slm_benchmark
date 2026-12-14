"use client";

import { useI18n } from "@/lib/i18n";
import type { SavingsGroup } from "@/lib/api/inference_savings";
import { formatMoney } from "./format";

const ROW = 34;
const BAR = 10;
const LABEL_W = 150;
const VALUE_W = 96;
const WIDTH = 640;

/** Paired horizontal bars per group: frontier cost (accent) vs self-hosted share (muted).
 * The caller picks which groups to draw. */
export function SavingsChart({ groups, currency }: { groups: SavingsGroup[]; currency: string }) {
  const { t, locale } = useI18n();
  const rows = groups;
  const max = Math.max(...rows.map((g) => Math.max(g.frontier_cost, g.self_hosted_cost)), 0);
  const plot = WIDTH - LABEL_W - VALUE_W;
  const scale = (v: number) => (max > 0 ? Math.max((v / max) * plot, v > 0 ? 2 : 0) : 0);
  const height = rows.length * ROW + 8;

  return (
    <div>
      <div className="mb-3 flex items-center gap-4 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-accent" />
          {t("Frontier API cost")}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-muted-foreground/40" />
          {t("Self-hosted cost")}
        </span>
      </div>
      <svg
        role="img"
        aria-label={t("Frontier API cost vs self-hosted cost")}
        viewBox={`0 0 ${WIDTH} ${height}`}
        className="w-full"
        style={{ maxHeight: height }}
      >
        {rows.map((g, i) => {
          const y = i * ROW + 4;
          return (
            <g key={g.key}>
              <title>
                {`${g.label}: ${formatMoney(g.frontier_cost, currency, locale)} / ${formatMoney(g.self_hosted_cost, currency, locale)}`}
              </title>
              <text
                x={0}
                y={y + BAR + 2}
                className="fill-foreground text-[11px]"
                dominantBaseline="middle"
              >
                {g.label.length > 22 ? `${g.label.slice(0, 21)}…` : g.label}
              </text>
              <rect
                x={LABEL_W}
                y={y}
                width={scale(g.frontier_cost)}
                height={BAR}
                rx={2}
                className="fill-accent"
              />
              <rect
                x={LABEL_W}
                y={y + BAR + 3}
                width={scale(g.self_hosted_cost)}
                height={BAR}
                rx={2}
                className="fill-muted-foreground/40"
              />
              <text
                x={WIDTH}
                y={y + BAR + 2}
                textAnchor="end"
                dominantBaseline="middle"
                className="fill-muted-foreground text-[11px] tabular-nums"
              >
                {formatMoney(g.savings, currency, locale)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
