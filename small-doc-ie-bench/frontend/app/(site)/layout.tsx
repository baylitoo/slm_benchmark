import type { Metadata } from "next";
import { BRAND } from "@/lib/brand";
import { SiteFooter, SiteHeader } from "@/components/site/SiteChrome";

export const metadata: Metadata = {
  title: { default: BRAND.platform, template: `%s | ${BRAND.platform}` },
  description: "Self-hosted small models for inference, document intelligence, AI security and workflows.",
};

/** Public marketing pages: no AuthGate, no Studio shell. */
export default function SiteLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-background">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2 focus:text-sm"
      >
        Skip to content
      </a>
      <SiteHeader />
      <main id="main" className="flex-1">
        {children}
      </main>
      <SiteFooter />
    </div>
  );
}
