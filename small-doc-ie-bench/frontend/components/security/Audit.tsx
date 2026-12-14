"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Download, ShieldCheck } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { Pager } from "../patterns/Pager";
import { ResultLine } from "../patterns/ResultLine";
import { StatRow, StatTile } from "../patterns/StatTile";
import { Table, type Column } from "../patterns/Table";
import { Toolbar } from "../patterns/Toolbar";
import { Alert, Badge, Button, Select, TextInput, type BadgeTone } from "../ui";
import { useI18n } from "@/lib/i18n";
import {
  auditEventsToCsv,
  getAuditSummary,
  listAuditEvents,
  type AuditEvent,
  type AuditPage,
  type AuditQuery,
  type AuditSummary,
  type AuditWindow,
} from "@/lib/api/security_audit";

const PAGE_SIZE = 25;
const EXPORT_MAX = 5000;
const ACTIONS = [
  "pii.detect",
  "anonymize",
  "deanonymize",
  "guardrails.check",
  "redact.pdf",
  "redact.pdf.apply",
  "verify",
  "verify.extraction",
  "gateway.chat",
  "policies.simulate",
  "retention.purge",
  "retention.erasure",
];
const VERDICTS = ["allowed", "flagged", "masked", "blocked", "error"];
const WINDOW_MS: Record<AuditWindow, number> = {
  "1h": 3_600_000,
  "24h": 86_400_000,
  "7d": 7 * 86_400_000,
  "30d": 30 * 86_400_000,
};

const VERDICT_TONE: Record<string, BadgeTone> = {
  allowed: "ok",
  flagged: "warn",
  masked: "info",
  blocked: "err",
  error: "err",
};

interface Filters {
  window: AuditWindow;
  action: string;
  verdict: string;
  key: string;
}

const DEFAULT_FILTERS: Filters = { window: "24h", action: "", verdict: "", key: "" };

function formatTime(iso: string | null): string {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function entitySummary(counts: Record<string, number>): string {
  const parts = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([type, n]) => `${type} ${n}`);
  return parts.length ? parts.join(", ") : "-";
}

function saveCsv(csv: string) {
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `security-audit-${new Date().toISOString().slice(0, 19).replace(/:/g, "")}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function Audit({ active }: { active: boolean }) {
  const { t } = useI18n();
  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS);
  // cursors[i] loads page i+1; page 1 has none.
  const [cursors, setCursors] = useState<(number | null)[]>([null]);
  const [page, setPage] = useState<AuditPage | null>(null);
  const [summary, setSummary] = useState<AuditSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  // Bumped by Fetch so the window is re-anchored to now.
  const [reloadTick, setReloadTick] = useState(0);

  const baseQuery = useMemo<AuditQuery>(
    () => ({
      action: filters.action || undefined,
      verdict: filters.verdict || undefined,
      key: filters.key.trim() || undefined,
      since: new Date(Date.now() - WINDOW_MS[filters.window]).toISOString(),
    }),
    [filters, reloadTick],
  );
  const cursor = cursors[cursors.length - 1];

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    setLoading(true);
    Promise.all([
      listAuditEvents({ ...baseQuery, cursor, limit: PAGE_SIZE }),
      getAuditSummary(filters.window),
    ])
      .then(([events, counts]) => {
        if (cancelled) return;
        setPage(events);
        setSummary(counts);
        setError(null);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setPage(null);
        setError(e);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [active, baseQuery, cursor, filters.window]);

  const update = useCallback((patch: Partial<Filters>) => {
    setFilters((f) => ({ ...f, ...patch }));
    setCursors([null]);
  }, []);

  const exportCsv = useCallback(async () => {
    setExporting(true);
    setExportError(null);
    try {
      const all: AuditEvent[] = [];
      let next: number | null = null;
      do {
        const chunk: AuditPage = await listAuditEvents({ ...baseQuery, cursor: next, limit: 500 });
        all.push(...chunk.events);
        next = chunk.next_cursor;
      } while (next !== null && all.length < EXPORT_MAX);
      saveCsv(auditEventsToCsv(all.slice(0, EXPORT_MAX)));
    } catch (e) {
      setExportError(e instanceof Error ? e.message : String(e));
    } finally {
      setExporting(false);
    }
  }, [baseQuery]);

  const columns: Column<AuditEvent>[] = [
    {
      key: "time",
      header: "Time",
      render: (e) => <span className="whitespace-nowrap tabular-nums">{formatTime(e.created_at)}</span>,
    },
    { key: "action", header: "Action", render: (e) => <span className="font-mono text-xs">{e.action}</span> },
    {
      key: "verdict",
      header: "Verdict",
      render: (e) => <Badge tone={VERDICT_TONE[e.verdict] ?? "neutral"}>{e.verdict}</Badge>,
    },
    {
      key: "entities",
      header: "Entities",
      render: (e) => <span className="text-xs">{entitySummary(e.entity_counts)}</span>,
    },
    {
      key: "latency",
      header: "Latency",
      className: "text-right",
      render: (e) => <span className="tabular-nums">{e.latency_ms == null ? "-" : `${e.latency_ms} ms`}</span>,
    },
    {
      key: "chars",
      header: "Input chars",
      className: "text-right",
      render: (e) => <span className="tabular-nums">{e.input_chars ?? "-"}</span>,
    },
    {
      key: "key",
      header: "API key",
      render: (e) => (
        <span className="font-mono text-xs text-muted-foreground" title={e.api_key_id ?? undefined}>
          {e.api_key_id ? e.api_key_id.slice(0, 8) : "-"}
        </span>
      ),
    },
    {
      key: "request",
      header: "Request",
      render: (e) => (
        <span className="font-mono text-xs text-muted-foreground" title={e.request_id ?? undefined}>
          {e.request_id ? e.request_id.slice(0, 12) : "-"}
        </span>
      ),
    },
  ];

  const total = page?.total ?? 0;
  const pageNumber = cursors.length;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const filtered =
    filters.action !== "" || filters.verdict !== "" || filters.key !== "" || filters.window !== "24h";

  return (
    <div>
      <PageHeader
        title="Audit log"
        subtitle="Every security decision, who made it and on what. Counts and labels only, never the inspected text."
        actions={
          <Button
            variant="secondary"
            onClick={exportCsv}
            loading={exporting}
            disabled={!total}
            title="Exports every event matching the filters (up to 5000)"
          >
            <Download className="h-4 w-4" />
            Export CSV
          </Button>
        }
      />

      <StatRow className="mb-5">
        <StatTile
          label="Events"
          value={summary?.events ?? "-"}
          detail={t("Last {window}", { window: filters.window })}
        />
        <StatTile label="Blocks" value={summary?.blocked ?? "-"} detail="Requests a guardrail refused" />
        <StatTile
          label="Entities masked"
          value={summary?.entities_masked ?? "-"}
          detail={t("{n} detected in total", { n: summary?.entities_detected ?? 0 })}
        />
      </StatRow>

      {exportError && (
        <div className="mb-3">
          <Alert tone="err">{exportError}</Alert>
        </div>
      )}

      <Toolbar onReset={() => update(DEFAULT_FILTERS)} resetDisabled={!filtered}>
        <Select
          aria-label="Time window"
          className="h-8 w-36 text-xs"
          value={filters.window}
          onChange={(e) => update({ window: e.target.value as AuditWindow })}
        >
          <option value="1h">Last hour</option>
          <option value="24h">Last 24 hours</option>
          <option value="7d">Last 7 days</option>
          <option value="30d">Last 30 days</option>
        </Select>
        <Select
          aria-label="Action"
          className="h-8 w-44 text-xs"
          value={filters.action}
          onChange={(e) => update({ action: e.target.value })}
        >
          <option value="">All actions</option>
          {ACTIONS.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </Select>
        <Select
          aria-label="Verdict"
          className="h-8 w-36 text-xs"
          value={filters.verdict}
          onChange={(e) => update({ verdict: e.target.value })}
        >
          <option value="">All verdicts</option>
          {VERDICTS.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </Select>
        <TextInput
          aria-label="API key id"
          placeholder="API key id"
          className="h-8 w-56 text-xs"
          value={filters.key}
          onChange={(e) => update({ key: e.target.value })}
        />
      </Toolbar>

      <ResultLine
        shown={page?.events.length ?? 0}
        total={total}
        noun="events"
        onFetch={() => {
          setCursors([null]);
          setReloadTick((n) => n + 1);
        }}
        fetching={loading}
        pager={
          <Pager
            page={pageNumber}
            pageCount={pageCount}
            onPrev={() => setCursors((c) => (c.length > 1 ? c.slice(0, -1) : c))}
            onNext={() => {
              const next = page?.next_cursor;
              if (loading || next == null) return;
              setCursors((c) => (c.includes(next) ? c : [...c, next]));
            }}
          />
        }
      />

      <Table
        columns={columns}
        rows={page ? page.events : null}
        getRowKey={(e) => String(e.id)}
        loading={loading}
        error={error}
        emptyLabel={filtered ? "No events match these filters" : "No security events yet"}
        emptyDescription="Events appear here as soon as the PII detection, anonymization or guardrails APIs are used. Only counts and labels are logged, never the text itself."
        emptyIcon={<ShieldCheck className="h-5 w-5" />}
      />
    </div>
  );
}
