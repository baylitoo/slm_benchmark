"use client";

import { CheckCircle2 } from "lucide-react";
import { Badge, Card, EmptyState } from "../../ui";
import { useI18n } from "@/lib/i18n";
import type { EInvoiceValidation } from "@/lib/api/documents_einvoice";

/** Validation findings, errors first, each with its EN 16931 rule id. */
export function Findings({ validation }: { validation: EInvoiceValidation }) {
  const { t, locale } = useI18n();
  const sorted = [...validation.findings].sort((a, b) =>
    a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1,
  );
  return (
    <Card
      title="Validation"
      subtitle={t("EN 16931 business rules, profile {profile}", { profile: validation.profile })}
      actions={
        <div className="flex items-center gap-2">
          <Badge tone={validation.errors ? "err" : "ok"}>
            {t("{n} errors", { n: validation.errors })}
          </Badge>
          <Badge tone={validation.warnings ? "warn" : "neutral"}>
            {t("{n} warnings", { n: validation.warnings })}
          </Badge>
        </div>
      }
    >
      {sorted.length === 0 ? (
        <EmptyState
          icon={<CheckCircle2 className="h-5 w-5 text-emerald-500" />}
          title="No findings"
          description="Every checked rule passes."
        />
      ) : (
        <ul className="divide-y divide-border rounded-lg border border-border">
          {sorted.map((f, i) => (
            <li key={`${f.rule}-${i}`} className="flex items-start gap-3 px-4 py-2.5 text-sm">
              <Badge tone={f.severity === "error" ? "err" : "warn"} className="shrink-0">
                {f.severity === "error" ? "Error" : "Warning"}
              </Badge>
              <span className="w-24 shrink-0 font-mono text-xs leading-6 text-muted-foreground">
                {f.rule}
              </span>
              <span className="min-w-0 text-foreground">
                {locale === "fr" ? f.message_fr : f.message}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
