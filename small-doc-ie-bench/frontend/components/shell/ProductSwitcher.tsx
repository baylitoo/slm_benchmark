"use client";

import { cn } from "@/lib/cn";
import { PRODUCTS, type ProductId } from "@/lib/products";
import { useI18n } from "@/lib/i18n";

/** Top-bar product tabs: text tabs with an underline on the current product. */
export function ProductSwitcher({
  product,
  onSelect,
}: {
  product: ProductId;
  onSelect: (id: ProductId) => void;
}) {
  const { t } = useI18n();
  return (
    <nav aria-label={t("Switch product")} className="hidden h-full items-stretch gap-5 md:flex">
      {PRODUCTS.map((p) => {
        const active = p.id === product;
        return (
          <button
            key={p.id}
            type="button"
            onClick={() => onSelect(p.id)}
            aria-current={active ? "page" : undefined}
            title={t(p.tagline)}
            className={cn(
              "relative flex items-center whitespace-nowrap text-[13px] transition-colors",
              active
                ? "font-semibold text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {t(p.name)}
            {active && <span aria-hidden className="absolute inset-x-0 bottom-0 h-0.5 bg-accent" />}
          </button>
        );
      })}
    </nav>
  );
}
