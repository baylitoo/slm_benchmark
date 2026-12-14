// Platform home: one summary folded from endpoints that already exist. Each
// source is independent; a missing or failing one becomes null, never an error.

import { request } from "./core";
import { getFleet } from "./fleet";
import { isLiveDeployment } from "./helpers";
import { getUsageSummary } from "./observability";
import { getDeployments } from "./serving";

export interface PlatformProductView {
  id: string;
  name: string;
  tagline: string;
  api_prefix: string;
}

export function getPlatformProducts(): Promise<PlatformProductView[]> {
  return request<PlatformProductView[]>("/v1/platform/products");
}

export interface HomeSummary {
  deployments: { live: number; total: number } | null;
  nodes: { online: number; total: number } | null;
  requests24h: number | null;
  /** Product ids the backend answered for; null when the manifest is unreachable. */
  products: string[] | null;
}

function settled<T>(r: PromiseSettledResult<T>): T | null {
  return r.status === "fulfilled" ? r.value : null;
}

export async function getHomeSummary(): Promise<HomeSummary> {
  const [deployments, fleet, usage, products] = await Promise.allSettled([
    getDeployments(),
    getFleet(),
    getUsageSummary("24h"),
    getPlatformProducts(),
  ]);
  const deps = settled(deployments);
  // An unavailable fleet observation (no catalog DB) is "unknown", not 0/0.
  const fleetView = settled(fleet);
  const nodes = fleetView?.observed_available ? fleetView.nodes : undefined;
  const rows = settled(usage)?.deployments;
  const manifest = settled(products);
  return {
    deployments: Array.isArray(deps)
      ? { live: deps.filter(isLiveDeployment).length, total: deps.length }
      : null,
    nodes: Array.isArray(nodes)
      ? { online: nodes.filter((n) => n.reporting).length, total: nodes.length }
      : null,
    requests24h: Array.isArray(rows) ? rows.reduce((sum, r) => sum + (r.requests ?? 0), 0) : null,
    products: Array.isArray(manifest) ? manifest.map((p) => p.id) : null,
  };
}
