import Link from "next/link";
import { ArrowRight, Calculator } from "lucide-react";
import { ButtonLink } from "./primitives";
import { ROI_HREF, USE_CASE_PAGES, useCaseHref } from "./use-cases";

export function UseCaseGrid() {
  return (
    <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {USE_CASE_PAGES.map(({ id, name, summary, icon: Icon }) => (
        <li key={id} data-testid="use-case-card">
          <Link
            href={useCaseHref(id)}
            className="group flex h-full flex-col rounded-xl border border-border bg-card p-5 shadow-card transition hover:border-accent/50 hover:shadow-glow"
          >
            <span className="mb-4 inline-flex h-9 w-9 items-center justify-center rounded-lg bg-accent/10 text-accent">
              <Icon className="h-[18px] w-[18px]" aria-hidden />
            </span>
            <span className="text-sm font-semibold text-foreground">{name}</span>
            <span className="mt-1.5 flex-1 text-sm leading-relaxed text-muted-foreground">{summary}</span>
            <span className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-accent">
              See the workflow
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" aria-hidden />
            </span>
          </Link>
        </li>
      ))}
    </ul>
  );
}

export function RoiBand() {
  return (
    <div className="flex flex-col items-start justify-between gap-5 rounded-xl border border-border bg-card p-6 shadow-card sm:flex-row sm:items-center">
      <div className="flex items-start gap-4">
        <span className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent">
          <Calculator className="h-5 w-5" aria-hidden />
        </span>
        <div>
          <p className="text-base font-semibold text-foreground">What would your volume cost on a frontier API?</p>
          <p className="mt-1 text-sm text-muted-foreground">
            Compare a per-token bill with a fixed self-hosted fleet, with your own prices.
          </p>
        </div>
      </div>
      <ButtonLink href={ROI_HREF} variant="secondary" className="shrink-0">
        Estimate your savings <ArrowRight className="h-4 w-4" aria-hidden />
      </ButtonLink>
    </div>
  );
}
