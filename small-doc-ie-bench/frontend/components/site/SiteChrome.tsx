import Link from "next/link";
import { ArrowRight, Menu } from "lucide-react";
import { BRAND } from "@/lib/brand";
import { PRODUCTS } from "@/lib/products";
import { ThemeToggle } from "@/components/ThemeToggle";
import { CONSOLE_HREF, CONTACT_EMAIL, SITE_BASE, productHref } from "./content";
import { ButtonLink, Container } from "./primitives";
import { ROI_HREF, USE_CASES_HREF } from "./use-cases";

const SOLUTION_LINKS = [
  { href: USE_CASES_HREF, label: "Use cases" },
  { href: ROI_HREF, label: "ROI calculator" },
];

export function BrandMark({ className }: { className?: string }) {
  return (
    <Link href={SITE_BASE} className={className} aria-label={`${BRAND.platform} home`}>
      <span className="flex items-center gap-2.5">
        {BRAND.logo ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={BRAND.logo} alt="" className="h-8 w-8" />
        ) : (
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent text-xs font-bold text-accent-foreground">
            {BRAND.mark}
          </span>
        )}
        <span className="text-sm font-semibold tracking-tight text-foreground">{BRAND.platform}</span>
      </span>
    </Link>
  );
}

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-border bg-background/85 backdrop-blur">
      <Container className="flex h-16 items-center justify-between gap-6">
        <BrandMark />
        <nav aria-label="Main" className="hidden items-center gap-1 lg:flex">
          {PRODUCTS.map((p) => (
            <Link
              key={p.id}
              href={productHref(p.id)}
              className="rounded-md px-3 py-2 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              {p.name}
            </Link>
          ))}
          <span className="mx-1 h-5 w-px bg-border" aria-hidden />
          {SOLUTION_LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className="rounded-md px-3 py-2 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="flex items-center gap-2">
          <ThemeToggle />
          <ButtonLink href={CONSOLE_HREF} className="hidden h-9 px-4 sm:inline-flex">
            Open the console
          </ButtonLink>
          <details className="relative lg:hidden [&_summary::-webkit-details-marker]:hidden">
            <summary
              className="grid h-9 w-9 cursor-pointer list-none place-items-center rounded-md border border-border bg-card text-muted-foreground"
              aria-label="Menu"
            >
              <Menu className="h-4 w-4" aria-hidden />
            </summary>
            <nav
              aria-label="Mobile"
              className="absolute right-0 mt-2 w-60 rounded-xl border border-border bg-elevated p-2 shadow-elevated"
            >
              {PRODUCTS.map((p) => (
                <Link
                  key={p.id}
                  href={productHref(p.id)}
                  className="block rounded-md px-3 py-2 text-sm text-foreground hover:bg-muted"
                >
                  {p.name}
                </Link>
              ))}
              <div className="my-1 border-t border-border" />
              {SOLUTION_LINKS.map((l) => (
                <Link key={l.href} href={l.href} className="block rounded-md px-3 py-2 text-sm text-foreground hover:bg-muted">
                  {l.label}
                </Link>
              ))}
              <Link
                href={CONSOLE_HREF}
                className="mt-1 flex items-center justify-between rounded-md px-3 py-2 text-sm font-medium text-accent hover:bg-muted"
              >
                Open the console <ArrowRight className="h-4 w-4" aria-hidden />
              </Link>
            </nav>
          </details>
        </div>
      </Container>
    </header>
  );
}

export function SiteFooter() {
  const year = new Date().getFullYear();
  return (
    <footer className="border-t border-border bg-card">
      <Container className="grid gap-10 py-12 sm:grid-cols-2 lg:grid-cols-5">
        <div className="lg:col-span-2">
          <BrandMark />
          <p className="mt-3 max-w-sm text-sm leading-relaxed text-muted-foreground">
            Self-hosted small models for inference, documents, security and workflows. Your data stays on your servers.
          </p>
        </div>
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Products</h2>
          <ul className="mt-3 space-y-2">
            {PRODUCTS.map((p) => (
              <li key={p.id}>
                <Link href={productHref(p.id)} className="text-sm text-foreground hover:text-accent">
                  {p.name}
                </Link>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Solutions</h2>
          <ul className="mt-3 space-y-2">
            {SOLUTION_LINKS.map((l) => (
              <li key={l.href}>
                <Link href={l.href} className="text-sm text-foreground hover:text-accent">
                  {l.label}
                </Link>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Company</h2>
          <ul className="mt-3 space-y-2">
            <li>
              <Link href={CONSOLE_HREF} className="text-sm text-foreground hover:text-accent">
                Console
              </Link>
            </li>
            <li>
              <a href={`mailto:${CONTACT_EMAIL}`} className="text-sm text-foreground hover:text-accent">
                {CONTACT_EMAIL}
              </a>
            </li>
          </ul>
        </div>
      </Container>
      <Container className="border-t border-border py-6 text-xs text-muted-foreground">
        &copy; {year} {BRAND.company}. All rights reserved.
      </Container>
    </footer>
  );
}
