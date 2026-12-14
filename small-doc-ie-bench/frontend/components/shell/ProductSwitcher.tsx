"use client";

import { cn } from "@/lib/cn";
import { PRODUCTS, type ProductId } from "@/lib/products";
import { useI18n } from "@/lib/i18n";

/** Top-bar product tabs: one per product line, opening that product's home. */
export function ProductSwitcher({
  product,
  onSelect,
}: {
  product: ProductId;
  onSelect: (id: ProductId) => void;
}) {
  const { t } = useI18n();
  return (
    <nav aria-label={t("Switch product")} className="hidden items-center gap-1 md:flex">
      {PRODUCTS.map((p) => {
        const Icon = p.icon;
        const active = p.id === product;
        return (
          <button
            key={p.id}
            type="button"
            onClick={() => onSelect(p.id)}
            aria-current={active ? "page" : undefined}
            title={t(p.tagline)}
            className={cn(
              "flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-sm font-medium transition",
              active
                ? "bg-accent/10 text-accent"
                : "text-muted-foreground hover:bg-muted hover:text-foreground",
            )}
          >
            <Icon className="h-4 w-4" />
            <span className="hidden xl:inline">{t(p.name)}</span>
          </button>
        );
      })}
    </nav>
  );
}
