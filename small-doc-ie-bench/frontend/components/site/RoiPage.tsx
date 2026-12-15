import { ContactCta } from "./Landing";
import { Container, Section } from "./primitives";
import { RoiCalculator } from "./RoiCalculator";
import { REFERENCE_PRICES } from "./roi";

export function RoiPage() {
  return (
    <>
      <section className="border-b border-border">
        <Container className="py-16 sm:py-20">
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-accent">ROI calculator</p>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-foreground sm:text-5xl">
            What would your volume cost on a frontier API?
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">
            Enter your document volume and prices. The estimate compares a per-token API bill with a fixed monthly cost
            for servers you run yourself.
          </p>
        </Container>
      </section>

      <Section>
        <RoiCalculator />
        <aside
          aria-label="Disclaimer"
          className="mt-8 rounded-xl border border-border bg-card p-5 text-sm leading-relaxed text-muted-foreground"
        >
          <p className="font-medium text-foreground">This is an estimate, not a quote.</p>
          <ul className="mt-2 list-disc space-y-1 pl-5">
            <li>
              Default API prices are public list prices in USD as of {REFERENCE_PRICES.asOf}, converted at{" "}
              {REFERENCE_PRICES.usdPerEur} USD per EUR: the same reference the console uses to price your usage.
              Pick another reference model or replace them with the prices in your contract.
            </li>
            <li>
              Server capacity is not modelled: check that the servers you enter can handle your volume. A benchmark on
              your own documents in the console tells you the throughput per server.
            </li>
            <li>
              Self-hosted cost covers the servers only. Staff time, storage and network are left out on both sides.
            </li>
            <li>Once deployed, the platform reports your actual usage priced at API rates.</li>
          </ul>
        </aside>
      </Section>

      <ContactCta />
    </>
  );
}
