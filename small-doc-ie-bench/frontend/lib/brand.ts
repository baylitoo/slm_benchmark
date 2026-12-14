// Brand identity in one place. The colors live in app/globals.css (CSS
// variables); names, wordmark and logo path live here.

export const BRAND = {
  company: "ADBI",
  platform: "ADBI AI Platform",
  /** Short mark shown in the collapsed sidebar and the avatar slot. */
  mark: "AD",
  /** Optional logo under public/; null falls back to the lettermark. */
  logo: null as string | null,
  version: "v2.0",
} as const;
