// Brand identity in one place. The colors live in app/globals.css (CSS
// variables); names, wordmark and logo paths live here. See docs/platform/brand.md.

export const BRAND = {
  company: "ADBI",
  platform: "ADBI AI Platform",
  /** Product label set next to the company wordmark. */
  product: "AI Platform",
  description:
    "Self-hosted AI platform by ADBI: inference, document intelligence, AI security and workflows on one core.",
  /** Short mark shown in the collapsed sidebar and the avatar slot. */
  mark: "AD",
  /** Official ADBI wordmark under public/; null falls back to the lettermark. */
  logo: "/brand/adbi-logo.png" as string | null,
  /** Square brand mark (favicon, collapsed rail). */
  logoMark: "/brand/adbi-mark.png",
  /** Intrinsic size of `logo`, used to keep its aspect ratio. */
  logoSize: { width: 232, height: 107 },
  version: "v2.0",
} as const;
