"use client";

import { Languages } from "lucide-react";
import { useI18n } from "@/lib/i18n";

export function LanguageToggle() {
  const { locale, toggleLocale, t } = useI18n();
  const nextLabel = locale === "en" ? "Switch to French" : "Switch to English";

  return (
    <button
      type="button"
      onClick={toggleLocale}
      aria-label={t(nextLabel)}
      title={t(nextLabel)}
      className="inline-flex h-8 items-center gap-1.5 rounded px-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
    >
      <Languages className="h-4 w-4" aria-hidden />
      <span>{locale === "en" ? "FR" : "EN"}</span>
    </button>
  );
}
