import { ArrowRight, Server } from "lucide-react";
import { BRAND } from "@/lib/brand";
import { PRODUCTS } from "@/lib/products";

const CLIENTS = ["Business apps (ERP, CRM)", "Internal assistants", "AI agents and MCP clients", "Batch scripts"];
const NODES = [
  { name: "node-a", models: ["lfm2.5-350m", "nuextract3"] },
  { name: "node-b", models: ["gliner-multi-pii", "embeddings"] },
];

function Arrow() {
  return (
    <div className="flex items-center justify-center text-muted-foreground" aria-hidden>
      <ArrowRight className="h-5 w-5 rotate-90 lg:rotate-0" />
    </div>
  );
}

function Column({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-border bg-card p-5 shadow-card">
      <p className="text-sm font-semibold text-foreground">{title}</p>
      <p className="mb-4 text-xs text-muted-foreground">{subtitle}</p>
      {children}
    </div>
  );
}

/** Your apps -> the platform API -> the serving fleet, as responsive boxes. */
export function ArchitectureDiagram() {
  return (
    <figure aria-label="Your applications call the platform API, which runs models on your serving fleet">
      <div className="grid items-stretch gap-3 lg:grid-cols-[1fr_auto_1.2fr_auto_1fr]">
        <Column title="Your apps and agents" subtitle="Anything that speaks HTTP">
          <ul className="space-y-2">
            {CLIENTS.map((c) => (
              <li key={c} className="rounded-md border border-border bg-muted px-3 py-2 text-xs text-foreground">
                {c}
              </li>
            ))}
          </ul>
        </Column>
        <Arrow />
        <div className="rounded-xl border border-accent/40 bg-accent/5 p-5 shadow-glow">
          <p className="text-sm font-semibold text-foreground">{BRAND.platform} API</p>
          <p className="mb-4 text-xs text-muted-foreground">OpenAI-compatible, X-API-Key, per tenant</p>
          <div className="grid grid-cols-2 gap-2">
            {PRODUCTS.map(({ id, name, icon: Icon }) => (
              <div key={id} className="flex items-center gap-2 rounded-md border border-border bg-card px-3 py-2">
                <Icon className="h-4 w-4 shrink-0 text-accent" aria-hidden />
                <span className="text-xs font-medium text-foreground">{name}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-xs text-muted-foreground">Routing, guardrails and audit on every request</p>
        </div>
        <Arrow />
        <Column title="Your serving fleet" subtitle="Your servers, your jurisdiction">
          <ul className="space-y-2">
            {NODES.map((n) => (
              <li key={n.name} className="rounded-md border border-border bg-muted px-3 py-2">
                <span className="flex items-center gap-2 text-xs font-medium text-foreground">
                  <Server className="h-3.5 w-3.5 text-muted-foreground" aria-hidden />
                  {n.name}
                </span>
                <span className="mt-1 block font-mono text-[11px] text-muted-foreground">{n.models.join(" · ")}</span>
              </li>
            ))}
          </ul>
        </Column>
      </div>
    </figure>
  );
}
