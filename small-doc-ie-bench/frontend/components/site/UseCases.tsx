import Link from "next/link";
import { ArrowRight, Mail } from "lucide-react";
import { productById } from "@/lib/products";
import { CONTACT_EMAIL, productHref } from "./content";
import { ContactCta } from "./Landing";
import { ButtonLink, Container, Section, SectionHeading } from "./primitives";
import { RoiBand, UseCaseGrid } from "./UseCaseStrip";
import { ROI_HREF, USE_CASE_PAGES, useCaseById, useCaseHref, type UseCaseId } from "./use-cases";
import { WorkflowDiagram } from "./WorkflowDiagram";

export function UseCasesIndex() {
  return (
    <>
      <section className="border-b border-border">
        <Container className="py-16 sm:py-20">
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-accent">Use cases</p>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-foreground sm:text-5xl">
            Document and data workflows, team by team.
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">
            Each use case is a workflow you can run on the platform: a trigger, a few model steps, and a connector into
            the system your team already uses.
          </p>
        </Container>
      </section>
      <Section>
        <UseCaseGrid />
        <div className="mt-10">
          <RoiBand />
        </div>
      </Section>
      <ContactCta />
    </>
  );
}

export function UseCasePage({ id }: { id: UseCaseId }) {
  const page = useCaseById(id);
  const Icon = page.icon;
  const mailto = `mailto:${CONTACT_EMAIL}?subject=${encodeURIComponent(`${page.name} use case`)}`;

  return (
    <>
      <section className="border-b border-border">
        <Container className="py-16 sm:py-24">
          <p className="mb-5 inline-flex items-center gap-2 text-sm font-medium text-accent">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-accent/10">
              <Icon className="h-4 w-4" aria-hidden />
            </span>
            {page.name}
          </p>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-foreground sm:text-5xl">{page.headline}</h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">{page.lede}</p>
          <div className="mt-8 flex flex-col gap-3 sm:flex-row">
            <ButtonLink href={mailto}>
              <Mail className="h-4 w-4" aria-hidden /> Talk to us about this use case
            </ButtonLink>
            <ButtonLink href={ROI_HREF} variant="secondary">
              Estimate your savings <ArrowRight className="h-4 w-4" aria-hidden />
            </ButtonLink>
          </div>
        </Container>
      </section>

      <Section>
        <div className="grid gap-10 lg:grid-cols-[1fr_1.2fr]">
          <SectionHeading eyebrow="The problem" title="Where the time goes today" />
          <ul className="space-y-4">
            {page.problem.map((point) => (
              <li key={point} className="flex gap-3 text-base leading-relaxed text-muted-foreground">
                <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden />
                {point}
              </li>
            ))}
          </ul>
        </div>
      </Section>

      <Section className="border-y border-border bg-card/50">
        <SectionHeading
          eyebrow="Workflows"
          title="How it runs"
          lede="Each workflow starts from a trigger, runs model steps on your fleet, and hands the result to a connector."
        />
        <div className="space-y-10">
          {page.flows.map((flow) => (
            <div key={flow.title}>
              <h3 className="text-base font-semibold text-foreground">{flow.title}</h3>
              <p className="mb-4 mt-1 text-sm text-muted-foreground">{flow.problem}</p>
              <WorkflowDiagram flow={flow} />
            </div>
          ))}
        </div>
      </Section>

      <Section>
        <div className="grid gap-10 lg:grid-cols-2">
          <div>
            <SectionHeading eyebrow="Built on" title="Products and endpoints" />
            <ul className="grid gap-3 sm:grid-cols-2" aria-label="Products used">
              {page.products.map((pid) => {
                const product = productById(pid);
                const PIcon = product.icon;
                return (
                  <li key={pid}>
                    <Link
                      href={productHref(pid)}
                      data-testid="use-case-product"
                      className="flex items-center gap-3 rounded-lg border border-border bg-card px-4 py-3 text-sm font-medium text-foreground shadow-card hover:border-accent/50"
                    >
                      <PIcon className="h-4 w-4 shrink-0 text-accent" aria-hidden />
                      {product.name}
                    </Link>
                  </li>
                );
              })}
            </ul>
            <ul className="mt-5 flex flex-wrap gap-2" aria-label="Endpoints used">
              {page.endpoints.map((ep) => (
                <li key={ep}>
                  <code className="rounded-md border border-border bg-muted px-2 py-1 font-mono text-xs text-foreground">{ep}</code>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <SectionHeading
              eyebrow="Outcomes"
              title="What the platform measures"
              lede="Measured on your own documents once deployed, in the console and through the API."
            />
            <dl className="grid gap-3 sm:grid-cols-2">
              {page.metrics.map((m) => (
                <div key={m.title} className="rounded-lg border border-border bg-card p-4 shadow-card">
                  <dt className="text-sm font-semibold text-foreground">{m.title}</dt>
                  <dd className="mt-1 text-sm leading-relaxed text-muted-foreground">{m.body}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </Section>

      <Section className="border-t border-border bg-card/50">
        <SectionHeading eyebrow="More use cases" title="Other teams on the same platform" />
        <ul className="flex flex-wrap gap-2">
          {USE_CASE_PAGES.filter((u) => u.id !== id).map((u) => (
            <li key={u.id}>
              <Link
                href={useCaseHref(u.id)}
                className="inline-flex rounded-full border border-border bg-card px-4 py-2 text-sm text-foreground hover:border-accent/50 hover:text-accent"
              >
                {u.name}
              </Link>
            </li>
          ))}
        </ul>
      </Section>

      <ContactCta />
    </>
  );
}
