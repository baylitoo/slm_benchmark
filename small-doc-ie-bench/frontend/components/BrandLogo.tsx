import { cn } from "@/lib/cn";
import { BRAND } from "@/lib/brand";

type Size = "sm" | "md";

const HEIGHT: Record<Size, number> = { sm: 18, md: 24 };

/**
 * ADBI lockup: the official wordmark (or the square mark) and, optionally, the
 * product name set beside it behind a hairline.
 */
export function BrandLogo({
  size = "md",
  variant = "wordmark",
  showProduct = false,
  tone = "default",
  className,
}: {
  size?: Size;
  variant?: "wordmark" | "mark";
  showProduct?: boolean;
  /** "inverse" sets the product label for a dark surface. */
  tone?: "default" | "inverse";
  className?: string;
}) {
  const height = HEIGHT[size];
  const label = showProduct ? BRAND.platform : BRAND.company;
  const src = variant === "mark" ? BRAND.logoMark : BRAND.logo;
  return (
    <span
      role="img"
      aria-label={label}
      data-size={size}
      className={cn("inline-flex select-none items-center gap-2.5", className)}
    >
      {src ? (
        <img src={src} alt="" style={{ height, width: "auto" }} className="shrink-0" />
      ) : (
        <span className="font-semibold tracking-tight" style={{ fontSize: height * 0.8 }}>
          {BRAND.company}
        </span>
      )}
      {showProduct && (
        <span
          aria-hidden="true"
          className={cn(
            "border-l pl-2.5 text-[13px] font-medium leading-none",
            tone === "inverse"
              ? "border-sidebar-border text-sidebar-foreground"
              : "border-border text-foreground",
          )}
        >
          {BRAND.product}
        </span>
      )}
    </span>
  );
}
