"use client";

import { PageHeader } from "../patterns/PageHeader";
import { Card } from "../ui";
import { PRODUCTS } from "@/lib/products";
import { BRAND } from "@/lib/brand";
import { useI18n } from "@/lib/i18n";
import type { SectionId } from "../shell/nav";
import type { OnNavigate } from "../shell/types";

/** Platform home: one card per product line. */
export function Home({ onNavigate }: { onNavigate: OnNavigate; active?: boolean }) {
  const { t } = useI18n();
  return (
    <div>
      <PageHeader title={BRAND.platform} />
      <div className="grid gap-4 sm:grid-cols-2">
        {PRODUCTS.map((p) => {
          const Icon = p.icon;
          return (
            <button key={p.id} type="button" onClick={() => onNavigate(p.home as SectionId)} className="text-left">
              <Card className="h-full p-5 transition hover:border-accent/40">
                <Icon className="h-5 w-5 text-accent" />
                <p className="mt-3 font-semibold text-foreground">{t(p.name)}</p>
                <p className="mt-1 text-sm text-muted-foreground">{t(p.tagline)}</p>
              </Card>
            </button>
          );
        })}
      </div>
    </div>
  );
}
