import { cn } from "@/lib/cn";
import { BRAND } from "@/lib/brand";

type Size = "sm" | "md";

const HEIGHT: Record<Size, number> = { sm: 20, md: 28 };

const PRODUCT_TEXT: Record<Size, string> = {
  sm: "text-[13px]",
  md: "text-base",
};

/**
 * ADBI brand lockup: the official wordmark (or the square mark) plus an
 * optional product label. The gradient artwork reads on light and dark
 * surfaces alike; the label uses `text-foreground` so it follows the theme.
 */
export function BrandLogo({
  size = "md",
  variant = "wordmark",
  showProduct = false,
  className,
}: {
  size?: Size;
  variant?: "wordmark" | "mark";
  showProduct?: boolean;
  className?: string;
}) {
  const height = HEIGHT[size];
  const label = showProduct ? BRAND.platform : BRAND.company;

  let art: React.ReactNode;
  if (variant === "mark") {
    art = (
      <img src={BRAND.logoMark} alt="" width={height} height={height} className="shrink-0" />
    );
  } else if (BRAND.logo) {
    const width = Math.round((height * BRAND.logoSize.width) / BRAND.logoSize.height);
    art = <img src={BRAND.logo} alt="" width={width} height={height} className="shrink-0" />;
  } else {
    art = (
      <span
        className="font-semibold tracking-tight text-foreground"
        style={{ fontFamily: "var(--font-display), var(--font-sans)", fontSize: height * 0.8 }}
      >
        {BRAND.company}
      </span>
    );
  }

  return (
    <span
      role="img"
      aria-label={label}
      data-size={size}
      className={cn("inline-flex select-none items-center gap-2", className)}
    >
      {art}
      {showProduct && (
        <span
          aria-hidden="true"
          className={cn("font-semibold tracking-tight text-foreground", PRODUCT_TEXT[size])}
          style={{ fontFamily: "var(--font-display), var(--font-sans)" }}
        >
          {BRAND.product}
        </span>
      )}
    </span>
  );
}
