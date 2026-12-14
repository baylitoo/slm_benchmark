import { ArrowRight, Mail } from "lucide-react";
import { productById, type ProductId } from "@/lib/products";
import { CONSOLE_HREF, CONTACT_EMAIL, PRODUCT_PAGES } from "./content";
import { ContactCta } from "./Landing";
import { ButtonLink, CodeBlock, Container, FaqList, FeatureGrid, Section, SectionHeading } from "./primitives";

export function ProductPage({ id }: { id: ProductId }) {
  const product = productById(id);
  const page = PRODUCT_PAGES[id];
  const Icon = product.icon;

  return (
    <>
      <section className="border-b border-border">
        <Container className="py-16 sm:py-24">
          <p className="mb-5 inline-flex items-center gap-2 text-sm font-medium text-accent">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-accent/10">
              <Icon className="h-4 w-4" aria-hidden />
            </span>
            {page.eyebrow}
          </p>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-foreground sm:text-5xl">
            {page.headline}
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">{page.lede}</p>
          <div className="mt-8 flex flex-col gap-3 sm:flex-row">
            <ButtonLink href={CONSOLE_HREF}>
              Open the console <ArrowRight className="h-4 w-4" aria-hidden />
            </ButtonLink>
            <ButtonLink href={`mailto:${CONTACT_EMAIL}`} variant="secondary">
              <Mail className="h-4 w-4" aria-hidden /> Contact
            </ButtonLink>
          </div>
        </Container>
      </section>

      <Section>
        <div className="grid gap-10 lg:grid-cols-[1fr_1.2fr]">
          <SectionHeading eyebrow="The problem" title={page.problem.title} />
          <ul className="space-y-4">
            {page.problem.points.map((point) => (
              <li key={point} className="flex gap-3 text-base leading-relaxed text-muted-foreground">
                <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden />
                {point}
              </li>
            ))}
          </ul>
        </div>
      </Section>

      <Section className="border-y border-border bg-card/50">
        <SectionHeading eyebrow="Capabilities" title={`What ${product.name} does`} lede={product.tagline} />
        <FeatureGrid items={page.capabilities} />
      </Section>

      <Section>
        <SectionHeading eyebrow="Example" title={page.example.title} />
        <div className="grid gap-4 lg:grid-cols-2">
          <CodeBlock label="Request" code={page.example.request} />
          <CodeBlock label="Response" code={page.example.response} />
        </div>
      </Section>

      <Section className="border-y border-border bg-card/50">
        <SectionHeading eyebrow="Integrations" title="Fits the stack you already have" />
        <FeatureGrid items={page.integrations} />
      </Section>

      <Section>
        <div className="grid gap-10 lg:grid-cols-[1fr_1.6fr]">
          <SectionHeading eyebrow="FAQ" title="Questions we hear" />
          <FaqList items={page.faq} />
        </div>
      </Section>

      <ContactCta />
    </>
  );
}
