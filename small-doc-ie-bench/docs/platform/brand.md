# ADBI AI Platform brand

The UI carries ADBI's public identity as observed on [adbi.fr](https://www.adbi.fr)
(its stylesheet's custom properties and its header logo). Everything below marked
**observed** was read from the live site; **proposed** items are ours and should be
replaced by official assets when available.

## Palette

The UI keeps ONE accent. Colours are RGB triples in `frontend/app/globals.css`.

| Role | Token | Light | Dark | Source |
| --- | --- | --- | --- | --- |
| Accent (buttons, active nav, links) | `--accent` | `#d81b72` | `#ff5fa2` | observed (`--accent` on adbi.fr, light / dark) |
| Text on accent | `--accent-foreground` | `#ffffff` (4.86:1) | `#1b1446` (6.0:1) | observed colours, pairing proposed for AA |
| Focus ring | `--ring` | `#d81b72` | `#ff5fa2` | follows accent |
| Surfaces, text, borders | `--background` … `--muted-foreground` | unchanged | unchanged | neutral console palette |

Brand colours used in artwork only (not tokens):

| Name | Hex | Source |
| --- | --- | --- |
| Violet | `#7a12a0` | observed (`--violet`) |
| Rose | `#f0257c` | observed (`--rose`) |
| Orange | `#ff6a13` | observed (`--orange`) |
| Night (headings) | `#1b1446` | observed (`--nuit`) |
| Gradient | `linear-gradient(100deg, #7a12a0 0%, #f0257c 52%, #ff6a13 100%)` | observed (`--degrade`) |

The gradient is for the logo and the mark. Do not use it on buttons, charts or
backgrounds; `--accent` is the only interactive colour.

## Typography

| Use | Font | Wiring |
| --- | --- | --- |
| UI text | Inter | `--font-sans` (next/font/google), observed as adbi.fr's `--sans` |
| Brand lockups, display | Sora | `--font-display` (next/font/google), observed as adbi.fr's `--display` |
| Code, ids, digests | JetBrains Mono | `--font-mono` |

`--font-display` is loaded in `app/layout.tsx`; Tailwind does not map it yet, so use
`style={{ fontFamily: "var(--font-display)" }}` or add a `display` family to
`tailwind.config.ts`.

## Logo

| Asset | File | Source |
| --- | --- | --- |
| Wordmark (lowercase "adbi", gradient) | `frontend/public/brand/adbi-logo.png` (240×120) | observed: `adbi.fr/logo-adbi-240.png` |
| Square mark (favicon, collapsed rail) | `frontend/public/brand/adbi-mark.svg`, mirrored to `frontend/app/icon.svg` | proposed |

Use the `BrandLogo` component, never an ad-hoc `<img>`:

```tsx
<BrandLogo size="sm" />                 // wordmark, 20px tall
<BrandLogo size="md" showProduct />     // wordmark + "AI Platform", 28px tall
<BrandLogo variant="mark" size="sm" />  // square mark
```

It sets `role="img"` with an `aria-label` ("ADBI" or "ADBI AI Platform").

### Do

- Keep the wordmark on plain `bg-card` / `bg-background` surfaces, light or dark.
- Keep clear space of at least half the logo height around it.
- Use `sm` in the sidebar / top bar, `md` on login and empty home screens.

### Don't

- Recolour, outline or re-typeset the wordmark; it is always the gradient artwork.
- Put the wordmark on the accent colour or on photos.
- Introduce a second accent or use violet/orange as UI colours.

## Replacing with official assets

Drop the official files in place (same names, so no code change is needed):

| Replace | With |
| --- | --- |
| `frontend/public/brand/adbi-logo.png` | official wordmark; if it is an SVG, save it as `adbi-logo.svg` and update `BRAND.logo` and `BRAND.logoSize` in `frontend/lib/brand.ts` |
| `frontend/public/brand/adbi-mark.svg` | official square symbol (also copy it to `frontend/app/icon.svg`, which Next serves as the favicon) |
| `frontend/app/globals.css` `--accent` / `--ring` | official primary colour, rechecking 4.5:1 for `--accent-foreground` on it |
