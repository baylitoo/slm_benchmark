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
    <nav
      aria-label={t("Switch product")}
      className="hidden h-full min-w-0 items-stretch gap-1 md:flex xl:gap-5"
    >
      {PRODUCTS.map((p) => {
        const active = p.id === product;
        const Icon = p.icon;
        return (
          <button
            key={p.id}
            type="button"
            onClick={() => onSelect(p.id)}
            aria-current={active ? "page" : undefined}
            aria-label={t(p.name)}
            title={`${t(p.name)} — ${t(p.tagline)}`}
            className={cn(
              // Names need the room of a wide screen; below it the tabs are
              // icons so the bar never pushes its right-hand controls out.
              "relative flex items-center whitespace-nowrap px-2 text-[13px] transition-colors xl:px-0",
              active
                ? "font-semibold text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Icon className="h-4 w-4 xl:hidden" />
            <span className="hidden xl:inline">{t(p.name)}</span>
            {active && <span aria-hidden className="absolute inset-x-0 bottom-0 h-0.5 bg-accent" />}
          </button>
        );
      })}
    </nav>
  );
}
