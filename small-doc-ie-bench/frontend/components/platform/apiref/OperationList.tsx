"use client";

import { Search } from "lucide-react";
import { TextInput } from "../../ui";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/cn";
import type { ProductGroup } from "@/lib/api/openapi";
import { MethodBadge } from "./MethodBadge";

export function OperationList({
  groups,
  query,
  onQuery,
  selectedId,
  onSelect,
}: {
  groups: ProductGroup[];
  query: string;
  onQuery: (q: string) => void;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const { t } = useI18n();
  return (
    <nav aria-label={t("Endpoints")} className="flex min-h-0 flex-col">
      <div className="relative mb-3">
        <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
        <TextInput
          type="search"
          value={query}
          onChange={(e) => onQuery(e.target.value)}
          placeholder="Search endpoints"
          aria-label="Search endpoints"
          className="h-9 pl-9"
        />
      </div>
      {groups.length === 0 ? (
        <p className="px-1 py-6 text-center text-xs text-muted-foreground">{t("No endpoint matches this search.")}</p>
      ) : (
        <div className="-mx-1 space-y-4 overflow-y-auto px-1 lg:max-h-[calc(100vh-15rem)]">
          {groups.map((group) => (
            <section key={group.product} aria-label={t(group.product)}>
              <h3 className="mb-1 flex items-center justify-between px-2 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                <span>{t(group.product)}</span>
                <span className="font-normal tabular-nums">{group.count}</span>
              </h3>
              {group.sections.map((section) => (
                <div key={section.tag || "_"} className="mb-1">
                  {section.tag && (
                    <p className="px-2 pb-0.5 pt-1.5 text-[11px] text-muted-foreground/80">{section.tag}</p>
                  )}
                  <ul>
                    {section.operations.map((op) => {
                      const active = op.id === selectedId;
                      return (
                        <li key={op.id}>
                          <button
                            type="button"
                            onClick={() => onSelect(op.id)}
                            aria-current={active ? "true" : undefined}
                            title={op.path}
                            className={cn(
                              "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs transition",
                              active ? "bg-accent/10 text-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground",
                            )}
                          >
                            <MethodBadge method={op.method} />
                            <span className="min-w-0 flex-1">
                              <span className={cn("block truncate", op.deprecated && "line-through")}>{op.summary}</span>
                              <span className="block truncate font-mono text-[10px] text-muted-foreground">{op.path}</span>
                            </span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </section>
          ))}
        </div>
      )}
    </nav>
  );
}
