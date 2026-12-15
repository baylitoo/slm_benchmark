"use client";

import { PageHeader } from "./PageHeader";
import { Badge, Card } from "../ui";
import { useI18n } from "@/lib/i18n";

/** Placeholder for a platform page that is wired into the nav but not built yet. */
export function PlannedPage({ title, subtitle }: { title: string; subtitle?: string }) {
  const { t } = useI18n();
  return (
    <div>
      <PageHeader title={title} subtitle={subtitle} actions={<Badge tone="neutral">{t("Planned")}</Badge>} />
      <Card className="p-6 text-sm text-muted-foreground">{t("This page is being built.")}</Card>
    </div>
  );
}
