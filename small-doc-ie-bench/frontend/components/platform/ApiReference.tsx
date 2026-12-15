"use client";

import { useEffect, useMemo, useState } from "react";
import useSWR from "swr";
import { BookOpen, ExternalLink, RotateCw } from "lucide-react";
import { Button, Card, EmptyState, Skeleton } from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { useI18n } from "@/lib/i18n";
import { API_BASE } from "@/lib/env";
import { fetchOpenApi, filterOperations, groupByProduct, listOperations } from "@/lib/api/openapi";
import { OperationList } from "./apiref/OperationList";
import { OperationDetail } from "./apiref/OperationDetail";

export function ApiReference({ active }: { active: boolean }) {
  const { t } = useI18n();
  // Fetch only once the page has been shown; keep the result after that.
  const [shown, setShown] = useState(active);
  useEffect(() => {
    if (active) setShown(true);
  }, [active]);
  const { data: doc, error, mutate } = useSWR(shown ? "platform:openapi.json" : null, fetchOpenApi, {
    revalidateOnFocus: false,
    shouldRetryOnError: false,
  });

  const operations = useMemo(() => (doc ? listOperations(doc) : []), [doc]);
  const [query, setQuery] = useState("");
  const groups = useMemo(() => groupByProduct(filterOperations(operations, query)), [operations, query]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selected =
    operations.find((o) => o.id === selectedId) ?? groups[0]?.sections[0]?.operations[0] ?? null;

  const header = (
    <PageHeader
      title="API reference"
      subtitle="Every platform endpoint by product, with examples you can run."
      actions={
        <a
          href={`${API_BASE}/openapi.json`}
          target="_blank"
          rel="noreferrer"
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-card px-3 text-xs font-medium text-foreground hover:bg-muted"
        >
          <ExternalLink className="h-3.5 w-3.5" />
          {t("OpenAPI JSON")}
        </a>
      }
    />
  );

  if (error) {
    return (
      <div>
        {header}
        <Card>
          <EmptyState
            icon={<BookOpen className="h-5 w-5" />}
            title="Couldn't load the API description"
            description={error instanceof Error ? error.message : "The server did not answer."}
          />
          <div className="mt-4 flex justify-center">
            <Button type="button" size="sm" variant="secondary" onClick={() => void mutate()}>
              <RotateCw className="h-3.5 w-3.5" />
              Retry
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  if (!doc) {
    return (
      <div>
        {header}
        <div className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
          <Skeleton className="h-96" />
          <Skeleton className="h-96" />
        </div>
      </div>
    );
  }

  return (
    <div>
      {header}
      <div className="grid items-start gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <Card className="lg:sticky lg:top-4" bodyClassName="p-3">
          <OperationList
            groups={groups}
            query={query}
            onQuery={setQuery}
            selectedId={selected?.id ?? null}
            onSelect={setSelectedId}
          />
        </Card>
        {selected ? (
          <OperationDetail key={selected.id} doc={doc} op={selected} />
        ) : (
          <EmptyState title="No endpoints" description="This server's API description lists no operations." />
        )}
      </div>
    </div>
  );
}
