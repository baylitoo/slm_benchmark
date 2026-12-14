import Link from "next/link";
import { ArrowRight, Mail } from "lucide-react";
import { BRAND } from "@/lib/brand";
import { PRODUCTS } from "@/lib/products";
import { ArchitectureDiagram } from "./ArchitectureDiagram";
import {
  CONSOLE_HREF,
  CONTACT_EMAIL,
  LANDING_SNIPPET,
  WHY_SELF_HOSTED,
  productHref,
} from "./content";
import { ButtonLink, CodeBlock, Container, FeatureGrid, Section, SectionHeading } from "./primitives";
import { RoiBand, UseCaseGrid } from "./UseCaseStrip";
import { USE_CASES_HREF } from "./use-cases";

function GridBackdrop() {
  return (
    <svg className="absolute inset-0 -z-10 h-full w-full text-border" aria-hidden>
      <defs>
        <pattern id="site-grid" width="40" height="40" patternUnits="userSpaceOnUse">
          <path d="M40 0H0V40" fill="none" stroke="currentColor" strokeWidth="1" />
        </pattern>
        <radialGradient id="site-fade" cx="50%" cy="0%" r="75%">
          <stop offset="0%" stopColor="white" stopOpacity="1" />
          <stop offset="100%" stopColor="white" stopOpacity="0" />
        </radialGradient>
        <mask id="site-mask">
          <rect width="100%" height="100%" fill="url(#site-fade)" />
        </mask>
      </defs>
      <rect width="100%" height="100%" fill="url(#site-grid)" mask="url(#site-mask)" />
    </svg>
  );
}

export function ContactCta() {
  return (
    <Section>
      <div className="relative overflow-hidden rounded-2xl border border-border bg-card px-6 py-12 text-center shadow-card sm:px-12">
        <div className="absolute inset-x-0 top-0 h-1 bg-accent" aria-hidden />
        <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">
          Run your first model on your own servers this week.
        </h2>
        <p className="mx-auto mt-3 max-w-xl text-muted-foreground">
          Already deployed? Open the console. Planning a rollout? Tell us about your documents and infrastructure.
        </p>
        <div className="mt-8 flex flex-col justify-center gap-3 sm:flex-row">
          <ButtonLink href={CONSOLE_HREF}>
            Open the console <ArrowRight className="h-4 w-4" aria-hidden />
          </ButtonLink>
          <ButtonLink href={`mailto:${CONTACT_EMAIL}`} variant="secondary">
            <Mail className="h-4 w-4" aria-hidden /> Contact
          </ButtonLink>
        </div>
      </div>
    </Section>
  );
}

export function Landing() {
  return (
    <>
      <section className="relative isolate overflow-hidden">
        <GridBackdrop />
        <Container className="grid items-center gap-12 py-20 sm:py-28 lg:grid-cols-[1.1fr_1fr]">
          <div>
            <p className="mb-5 inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1 text-xs font-medium text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full bg-accent" aria-hidden />
              {BRAND.platform}
            </p>
            <h1 className="text-4xl font-semibold tracking-tight text-foreground sm:text-5xl lg:text-[3.4rem] lg:leading-[1.05]">
              Production AI that never leaves <span className="text-accent">your servers</span>.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted-foreground">
              Small, specialised models for inference, document intelligence, AI security and workflows, running on
              your own infrastructure behind one OpenAI-compatible API.
            </p>
            <div className="mt-8 flex flex-col gap-3 sm:flex-row">
              <ButtonLink href={CONSOLE_HREF}>
                Open the console <ArrowRight className="h-4 w-4" aria-hidden />
              </ButtonLink>
              <ButtonLink href={`mailto:${CONTACT_EMAIL}`} variant="secondary">
                <Mail className="h-4 w-4" aria-hidden /> Contact
              </ButtonLink>
            </div>
          </div>
          <CodeBlock label="One endpoint for every app" code={LANDING_SNIPPET} />
        </Container>
      </section>

      <Section id="products" className="border-t border-border bg-card/50">
        <SectionHeading
          id="products-heading"
          eyebrow="Products"
          title="Four products, one inference core"
          lede="Start with the one you need. They share the same models, keys, fleet and audit trail."
        />
        <ul aria-labelledby="products-heading" className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {PRODUCTS.map(({ id, name, tagline, icon: Icon }) => (
            <li key={id} data-testid="product-card">
              <Link
                href={productHref(id)}
                className="group flex h-full flex-col rounded-xl border border-border bg-card p-5 shadow-card transition hover:border-accent/50 hover:shadow-glow"
              >
                <span className="mb-4 inline-flex h-10 w-10 items-center justify-center rounded-lg bg-accent/10 text-accent">
                  <Icon className="h-5 w-5" aria-hidden />
                </span>
                <span className="text-base font-semibold text-foreground">{name}</span>
                <span className="mt-1.5 flex-1 text-sm leading-relaxed text-muted-foreground">{tagline}</span>
                <span className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-accent">
                  Learn more
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" aria-hidden />
                </span>
              </Link>
            </li>
          ))}
        </ul>
      </Section>

      <Section id="why">
        <SectionHeading
          eyebrow="Why self-hosted small models"
          title="The right model size, in the right place"
          lede="Most production AI tasks are narrow: classify, extract, redact, summarise. Small models handle them well, and running them yourself changes the economics."
        />
        <FeatureGrid items={WHY_SELF_HOSTED} columns={4} />
      </Section>

      <Section id="architecture" className="border-y border-border bg-card/50">
        <SectionHeading
          eyebrow="How it fits"
          title="A platform API between your apps and your hardware"
          lede="Your applications call one API. The platform routes each request to a model on your serving fleet, with security checks and an audit trail on the way."
        />
        <ArchitectureDiagram />
      </Section>

      <Section id="use-cases">
        <SectionHeading
          eyebrow="Use cases"
          title="What teams build on it"
          lede="Finance, HR, insurance, legal, support and compliance: each one a workflow from trigger to connector."
        />
        <UseCaseGrid />
        <p className="mt-6">
          <Link href={USE_CASES_HREF} className="inline-flex items-center gap-1 text-sm font-medium text-accent hover:underline">
            All use cases <ArrowRight className="h-4 w-4" aria-hidden />
          </Link>
        </p>
        <div className="mt-10">
          <RoiBand />
        </div>
      </Section>

      <ContactCta />
    </>
  );
}
