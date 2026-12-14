import type { Config } from "tailwindcss";
import colors from "tailwindcss/colors";

/**
 * Semantic, theme-aware color tokens backed by CSS variables (see globals.css).
 * Each token is an "R G B" triple so Tailwind's `/<alpha>` opacity syntax works
 * (e.g. `bg-accent/15`). Light/dark values flip via the `.dark` class that
 * next-themes toggles on <html>.
 */
const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        // Semantic tokens.
        background: "rgb(var(--background) / <alpha-value>)",
        foreground: "rgb(var(--foreground) / <alpha-value>)",
        card: "rgb(var(--card) / <alpha-value>)",
        elevated: "rgb(var(--elevated) / <alpha-value>)",
        border: "rgb(var(--border) / <alpha-value>)",
        input: "rgb(var(--input) / <alpha-value>)",
        ring: "rgb(var(--ring) / <alpha-value>)",
        muted: "rgb(var(--muted) / <alpha-value>)",
        "muted-foreground": "rgb(var(--muted-foreground) / <alpha-value>)",
        accent: "rgb(var(--accent) / <alpha-value>)",
        "accent-foreground": "rgb(var(--accent-foreground) / <alpha-value>)",

        // Errors are red, never pink: every `rose-*` utility in the app
        // resolves to the red scale.
        rose: colors.red,
        pink: colors.red,
        // Stray indigo/violet utilities fall onto the brand purple scale.
        indigo: colors.purple,
        violet: colors.purple,

        sidebar: {
          DEFAULT: "rgb(var(--sidebar) / <alpha-value>)",
          foreground: "rgb(var(--sidebar-foreground) / <alpha-value>)",
          muted: "rgb(var(--sidebar-muted) / <alpha-value>)",
          border: "rgb(var(--sidebar-border) / <alpha-value>)",
          active: "rgb(var(--sidebar-active) / <alpha-value>)",
        },

        // Legacy aliases kept so any un-migrated markup still resolves.
        ink: "rgb(var(--background) / <alpha-value>)",
        panel: "rgb(var(--card) / <alpha-value>)",
        edge: "rgb(var(--border) / <alpha-value>)",
      },
      fontFamily: {
        sans: [
          "var(--font-sans)",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
        mono: [
          "var(--font-mono)",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Consolas",
          "monospace",
        ],
      },
      borderRadius: {
        // A console, not a consumer app: tight corners everywhere.
        sm: "0.125rem",
        DEFAULT: "0.1875rem",
        md: "0.25rem",
        lg: "0.3125rem",
        xl: "0.375rem",
        "2xl": "0.5rem",
      },
      boxShadow: {
        card: "0 1px 0 0 rgb(27 23 46 / 0.03)",
        elevated: "0 12px 32px -12px rgb(27 23 46 / 0.30), 0 2px 6px -2px rgb(27 23 46 / 0.14)",
        glow: "0 0 0 1px rgb(var(--accent) / 0.35)",
      },
      keyframes: {
        "fade-in": {
          from: { opacity: "0", transform: "translateY(4px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
        shimmer: {
          "100%": { transform: "translateX(100%)" },
        },
        "pulse-dot": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.35" },
        },
      },
      animation: {
        "fade-in": "fade-in 0.25s ease-out",
        shimmer: "shimmer 1.6s infinite",
        "pulse-dot": "pulse-dot 1.4s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
