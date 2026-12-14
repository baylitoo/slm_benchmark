"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Download, Eraser, Plus, ShieldCheck, Trash2 } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { ResultLine } from "../patterns/ResultLine";
import { StatRow, StatTile } from "../patterns/StatTile";
import { Table, type Column } from "../patterns/Table";
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  IconButton,
  Segmented,
  Select,
  TextInput,
  type BadgeTone,
} from "../ui";
import { useI18n } from "@/lib/i18n";
import { ApiError } from "@/lib/api/core";
import { toUserMessage } from "@/lib/errors";
import {
  createErasureRequest,
  downloadErasureCertificate,
  executeErasureRequest,
  getRetentionRules,
  listErasureRequests,
  previewPurge,
  runPurge,
  saveRetentionRules,
  type DataClassView,
  type ErasureRequest,
  type Identifier,
  type IdentifierKind,
  type PurgeResult,
  type RetentionRules,
} from "@/lib/api/security_retention";

const CLASS_LABELS: Record<string, string> = {
  review_tasks: "Review tasks",
  extraction_results: "Extraction results",
  batches: "Batch jobs",
  agent_runs: "Agent runs",
  usage_records: "Usage records",
  artifacts: "Benchmark artifacts",
  workflow_runs: "Workflow runs",
  search_collections: "Search collections",
  audit_events: "Audit events",
  anonymization_vault: "Anonymization vault",
};

const KEEP_PRESETS = [30, 90, 180, 365, 730, 1825, 3650];

const KIND_LABELS: Record<IdentifierKind, string> = {
  email: "Email",
  phone: "Phone",
  name: "Full name",
  customer_id: "Customer ID",
};

const SKIP_LABELS: Record<string, string> = {
  keep_forever: "Kept forever",
  legal_hold: "Legal hold",
  unavailable: "Not available",
};

const OPERATOR_REQUIRED = "An operator key is required to change retention or erase data.";

function classLabel(name: string): string {
  return CLASS_LABELS[name] ?? name.replace(/_/g, " ");
}

function formatTime(iso: string | null): string {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function isForbidden(e: unknown): boolean {
  return e instanceof ApiError && e.status === 403;
}

interface Draft {
  keep: string;
  legal_hold: boolean;
}

function draftsFrom(rules: RetentionRules): Record<string, Draft> {
  return Object.fromEntries(
    rules.classes.map((c) => [
      c.name,
      {
        keep: c.rule.keep_days == null ? "forever" : String(c.rule.keep_days),
        legal_hold: c.rule.legal_hold,
      },
    ]),
  );
}

function ActionError({ error, className }: { error: unknown; className?: string }) {
  const { t } = useI18n();
  if (error == null) return null;
  return (
    <Alert tone={isForbidden(error) ? "warn" : "err"} className={className}>
      {isForbidden(error) ? t(OPERATOR_REQUIRED) : toUserMessage(error)}
    </Alert>
  );
}

export function Retention({ active }: { active: boolean }) {
  const { t } = useI18n();
  const [tab, setTab] = useState<"rules" | "erasure">("rules");
  // Operators may act for any tenant; for other callers the server ignores it.
  const [tenantInput, setTenantInput] = useState("");
  const [tenant, setTenant] = useState<string | undefined>(undefined);
  return (
    <div>
      <PageHeader
        title="Data retention"
        subtitle="Retention rules, automatic purge and right-to-erasure requests."
        actions={
          <>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                setTenant(tenantInput.trim() || undefined);
              }}
            >
              <TextInput
                aria-label="Tenant"
                className="h-8 w-44 text-xs"
                placeholder={t("Tenant (operators)")}
                value={tenantInput}
                onChange={(e) => setTenantInput(e.target.value)}
                onBlur={() => setTenant(tenantInput.trim() || undefined)}
              />
            </form>
            <Segmented
            value={tab}
            onChange={setTab}
            options={[
              { value: "rules", label: "Retention rules", icon: ShieldCheck },
              { value: "erasure", label: "Erasure requests", icon: Eraser },
            ]}
          />
          </>
        }
      />
      {tab === "rules" ? (
        <RulesPanel active={active} tenant={tenant} />
      ) : (
        <ErasurePanel active={active} tenant={tenant} />
      )}
    </div>
  );
}

// ---------------------------------------------------------------- rules

function RulesPanel({ active, tenant }: { active: boolean; tenant?: string }) {
  const { t } = useI18n();
  const [rules, setRules] = useState<RetentionRules | null>(null);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [actionError, setActionError] = useState<unknown>(null);
  const [saving, setSaving] = useState(false);
  const [preview, setPreview] = useState<PurgeResult | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [purging, setPurging] = useState(false);
  const [purged, setPurged] = useState<PurgeResult | null>(null);
  // Responses for a tenant that is no longer selected are dropped, so rules
  // shown (and saved) always belong to the current target.
  const tenantRef = useRef(tenant);

  const load = useCallback(() => {
    const requested = tenant;
    setLoading(true);
    getRetentionRules(requested)
      .then((r) => {
        if (tenantRef.current !== requested) return;
        setRules(r);
        setDrafts(draftsFrom(r));
        setError(null);
      })
      .catch((e: unknown) => {
        if (tenantRef.current === requested) setError(e);
      })
      .finally(() => {
        if (tenantRef.current === requested) setLoading(false);
      });
  }, [tenant]);

  useEffect(() => {
    tenantRef.current = tenant;
    setRules(null);
    setDrafts({});
    setPreview(null);
    setPurged(null);
  }, [tenant]);

  useEffect(() => {
    if (active) load();
  }, [active, load]);

  const dirty = useMemo(() => {
    if (!rules) return false;
    const saved = draftsFrom(rules);
    return rules.classes.some(
      (c) =>
        saved[c.name]?.keep !== drafts[c.name]?.keep ||
        saved[c.name]?.legal_hold !== drafts[c.name]?.legal_hold,
    );
  }, [rules, drafts]);

  function setDraft(name: string, patch: Partial<Draft>) {
    setDrafts((d) => ({ ...d, [name]: { ...d[name], ...patch } }));
  }

  async function save() {
    if (!rules) return;
    const target = tenant;
    setSaving(true);
    setActionError(null);
    try {
      const next = await saveRetentionRules(
        rules.classes.map((c) => ({
          data_class: c.name,
          keep_days: drafts[c.name].keep === "forever" ? null : Number(drafts[c.name].keep),
          legal_hold: drafts[c.name].legal_hold,
        })),
        target,
      );
      if (tenantRef.current !== target) return;
      setRules(next);
      setDrafts(draftsFrom(next));
    } catch (e) {
      setActionError(e);
    } finally {
      setSaving(false);
    }
  }

  async function openPreview() {
    setPreviewing(true);
    setActionError(null);
    setPurged(null);
    try {
      setPreview(await previewPurge(tenant));
    } catch (e) {
      setActionError(e);
    } finally {
      setPreviewing(false);
    }
  }

  async function purge() {
    setPurging(true);
    try {
      setPurged(await runPurge(tenant));
      load();
    } catch (e) {
      setActionError(e);
    } finally {
      setPreview(null);
      setPurging(false);
    }
  }

  const classes = rules?.classes ?? null;
  const totalItems = classes?.reduce((n, c) => n + c.count, 0) ?? 0;
  const withRule = classes?.filter((c) => c.rule.keep_days != null).length ?? 0;
  const holds = classes?.filter((c) => c.rule.legal_hold).length ?? 0;
  const eligible = preview?.total_eligible ?? 0;

  const columns: Column<DataClassView>[] = [
    {
      key: "name",
      header: "Data class",
      sortAccessor: (c) => classLabel(c.name),
      render: (c) => (
        <div className="min-w-0">
          <p className="font-medium text-foreground">{t(classLabel(c.name))}</p>
          <p className="text-xs text-muted-foreground">{t(c.description)}</p>
        </div>
      ),
    },
    {
      key: "count",
      header: "Items",
      className: "text-right tabular-nums",
      sortAccessor: (c) => c.count,
      render: (c) => (c.available ? c.count.toLocaleString() : "-"),
    },
    {
      key: "oldest",
      header: "Oldest item",
      sortAccessor: (c) => c.oldest_age_days,
      render: (c) =>
        c.oldest_age_days == null ? (
          <span className="text-muted-foreground">-</span>
        ) : (
          <span title={formatTime(c.oldest_at)}>{t("{n} days", { n: c.oldest_age_days })}</span>
        ),
    },
    {
      key: "keep",
      header: "Keep for",
      render: (c) => {
        const value = drafts[c.name]?.keep ?? "forever";
        const presets =
          value !== "forever" && !KEEP_PRESETS.includes(Number(value))
            ? [...KEEP_PRESETS, Number(value)].sort((a, b) => a - b)
            : KEEP_PRESETS;
        return (
          <Select
            aria-label={`${t("Keep for")} ${t(classLabel(c.name))}`}
            className="h-8 w-36 text-xs"
            value={value}
            onChange={(e) => setDraft(c.name, { keep: e.target.value })}
          >
            <option value="forever">{t("Forever")}</option>
            {presets.map((d) => (
              <option key={d} value={String(d)}>
                {t("{n} days", { n: d })}
              </option>
            ))}
          </Select>
        );
      },
    },
    {
      key: "hold",
      header: "Legal hold",
      render: (c) => (
        <Checkbox
          aria-label={`${t("Legal hold")} ${t(classLabel(c.name))}`}
          label=""
          checked={drafts[c.name]?.legal_hold ?? false}
          onChange={(e) => setDraft(c.name, { legal_hold: e.target.checked })}
        />
      ),
    },
    {
      key: "last",
      header: "Last purge",
      render: (c) => (
        <span className="text-xs text-muted-foreground">
          {c.rule.last_purged_at
            ? `${formatTime(c.rule.last_purged_at)} · ${c.rule.last_purged_count ?? 0}`
            : t("Never")}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-4">
      <StatRow>
        <StatTile label="Stored items" value={totalItems.toLocaleString()} />
        <StatTile
          label="Classes with a retention period"
          value={`${withRule} / ${classes?.length ?? 0}`}
        />
        <StatTile label="Legal holds" value={holds} />
      </StatRow>

      <ActionError error={actionError} />
      {purged && (
        <Alert tone="info">
          {t("Purge complete: {n} items deleted.", { n: purged.total_purged })}
        </Alert>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <ResultLine
          shown={classes?.length ?? 0}
          total={classes?.length ?? 0}
          noun={rules ? `data classes · ${rules.tenant_id}` : "data classes"}
          onFetch={load}
          fetching={loading}
        />
        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={openPreview}
            loading={previewing}
            disabled={dirty || !classes}
          >
            {t("Preview purge")}
          </Button>
          <Button size="sm" onClick={save} loading={saving} disabled={!dirty}>
            {t("Save rules")}
          </Button>
        </div>
      </div>
      {dirty && (
        <p className="text-xs text-muted-foreground">
          {t("Unsaved changes. Save the rules before previewing a purge.")}
        </p>
      )}

      <Table
        columns={columns}
        rows={classes}
        getRowKey={(c) => c.name}
        loading={loading}
        error={error}
        emptyLabel="No data classes"
      />
      <p className="text-xs text-muted-foreground">
        {t(
          "A daily job applies these rules. Without a retention period data is kept forever; a legal hold always wins over the period.",
        )}
      </p>

      <Dialog
        open={preview != null}
        onClose={() => setPreview(null)}
        title="Purge preview"
        subtitle="Nothing has been deleted yet."
        className="max-w-lg"
        footer={
          <>
            <Button variant="secondary" size="sm" onClick={() => setPreview(null)}>
              {t("Cancel")}
            </Button>
            <Button
              variant="danger"
              size="sm"
              onClick={purge}
              loading={purging}
              disabled={eligible === 0}
            >
              <Trash2 className="h-3.5 w-3.5" />
              {t("Purge {n} items", { n: eligible })}
            </Button>
          </>
        }
      >
        <ul className="divide-y divide-border/60 rounded-md border border-border text-sm">
          {preview?.classes.map((c) => (
            <li key={c.name} className="flex items-center justify-between gap-3 px-3 py-2">
              <span className="text-foreground">{t(classLabel(c.name))}</span>
              {c.skipped ? (
                <Badge tone={c.skipped === "legal_hold" ? "warn" : "neutral"}>
                  {SKIP_LABELS[c.skipped] ?? c.skipped}
                </Badge>
              ) : (
                <span className="tabular-nums text-foreground">
                  {t("{n} older than {days} days", { n: c.eligible, days: c.keep_days ?? 0 })}
                </span>
              )}
            </li>
          ))}
        </ul>
      </Dialog>
    </div>
  );
}

// ---------------------------------------------------------------- erasure

const STATUS_TONE: Record<string, BadgeTone> = {
  review: "warn",
  completed: "ok",
  incomplete: "warn",
};

const STATUS_LABEL: Record<string, string> = {
  review: "Awaiting review",
  completed: "Erased",
  incomplete: "Partly erased",
};

function ErasurePanel({ active, tenant }: { active: boolean; tenant?: string }) {
  const { t } = useI18n();
  const [requests, setRequests] = useState<ErasureRequest[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [wizard, setWizard] = useState<ErasureRequest | "new" | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    listErasureRequests(tenant)
      .then((r) => {
        setRequests(r);
        setError(null);
      })
      .catch((e: unknown) => setError(e))
      .finally(() => setLoading(false));
  }, [tenant]);

  useEffect(() => {
    if (active) load();
  }, [active, load]);

  const columns: Column<ErasureRequest>[] = [
    {
      key: "id",
      header: "Request",
      render: (r) => <span className="font-mono text-xs">{r.id.slice(0, 15)}</span>,
    },
    {
      key: "status",
      header: "Status",
      render: (r) => (
        <Badge tone={STATUS_TONE[r.status] ?? "neutral"}>
          {t(STATUS_LABEL[r.status] ?? r.status)}
        </Badge>
      ),
    },
    {
      key: "identifiers",
      header: "Identifiers",
      render: (r) => r.identifiers.map((i) => t(KIND_LABELS[i.kind] ?? i.kind)).join(", "),
    },
    {
      key: "found",
      header: "Items found",
      className: "text-right tabular-nums",
      sortAccessor: (r) => r.total_found,
      render: (r) => r.total_found,
    },
    {
      key: "created",
      header: "Created",
      sortAccessor: (r) => r.created_at,
      render: (r) => formatTime(r.created_at),
    },
    {
      key: "executed",
      header: "Erased on",
      render: (r) => formatTime(r.executed_at),
    },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <ResultLine
          shown={requests?.length ?? 0}
          total={requests?.length ?? 0}
          noun="requests"
          onFetch={load}
          fetching={loading}
        />
        <Button size="sm" onClick={() => setWizard("new")}>
          <Plus className="h-3.5 w-3.5" />
          {t("New erasure request")}
        </Button>
      </div>
      <Table
        columns={columns}
        rows={requests}
        getRowKey={(r) => r.id}
        loading={loading}
        error={error}
        onRowClick={(r) => setWizard(r)}
        emptyLabel="No erasure requests yet"
        emptyDescription="Search every store for a data subject, review what was found, then erase it and keep the certificate."
        emptyIcon={<Eraser className="h-5 w-5" />}
      />
      {wizard != null && (
        <ErasureWizard
          initial={wizard === "new" ? null : wizard}
          tenant={tenant}
          onClose={() => {
            setWizard(null);
            load();
          }}
        />
      )}
    </div>
  );
}

type Step = "identifiers" | "findings" | "certificate";

export function ErasureWizard({
  initial,
  tenant,
  onClose,
}: {
  initial: ErasureRequest | null;
  tenant?: string;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [request, setRequest] = useState<ErasureRequest | null>(initial);
  const [identifiers, setIdentifiers] = useState<Identifier[]>([{ kind: "email", value: "" }]);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const step: Step = !request
    ? "identifiers"
    : request.status === "review"
      ? "findings"
      : "certificate";

  function update(index: number, patch: Partial<Identifier>) {
    setIdentifiers((list) => list.map((item, i) => (i === index ? { ...item, ...patch } : item)));
  }

  async function search() {
    setBusy(true);
    setError(null);
    try {
      const created = await createErasureRequest(
        identifiers.filter((i) => i.value.trim()).map((i) => ({ ...i, value: i.value.trim() })),
        tenant,
      );
      // The values are not kept once the search ran.
      setIdentifiers([{ kind: "email", value: "" }]);
      setRequest(created);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  async function execute() {
    if (!request) return;
    setBusy(true);
    setError(null);
    try {
      setRequest(await executeErasureRequest(request.id, tenant));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const erasable = request
    ? Object.values(request.findings)
        .filter((f) => !f.legal_hold)
        .reduce((n, f) => n + f.count, 0)
    : 0;
  const canSearch = identifiers.some((i) => i.value.trim().length > 0);

  const footer =
    step === "identifiers" ? (
      <>
        <Button variant="secondary" size="sm" onClick={onClose}>
          {t("Cancel")}
        </Button>
        <Button size="sm" onClick={search} loading={busy} disabled={!canSearch}>
          {t("Search all data")}
        </Button>
      </>
    ) : step === "findings" ? (
      <>
        <Button variant="secondary" size="sm" onClick={onClose}>
          {t("Close")}
        </Button>
        <Button
          variant="danger"
          size="sm"
          onClick={execute}
          loading={busy}
          disabled={!confirmed || erasable === 0}
        >
          <Eraser className="h-3.5 w-3.5" />
          {t("Erase {n} items", { n: erasable })}
        </Button>
      </>
    ) : (
      <>
        <Button
          variant="secondary"
          size="sm"
          onClick={() => request && downloadErasureCertificate(request.id, tenant).catch(setError)}
        >
          <Download className="h-3.5 w-3.5" />
          {t("Download certificate")}
        </Button>
        <Button size="sm" onClick={onClose}>
          {t("Done")}
        </Button>
      </>
    );

  return (
    <Dialog
      open
      onClose={onClose}
      title={
        step === "identifiers"
          ? "New erasure request"
          : step === "findings"
            ? "Review findings"
            : "Erasure certificate"
      }
      subtitle={request ? request.id : "Right to erasure (GDPR art. 17)"}
      className="max-w-2xl"
      footer={footer}
    >
      <ActionError error={error} className="mb-3" />

      {step === "identifiers" && (
        <div className="space-y-3">
          <p className="text-xs text-muted-foreground">
            {t(
              "Enter what identifies the person. Emails and phone numbers are matched in normalized form; the values are only hashed, never stored.",
            )}
          </p>
          {identifiers.map((item, index) => (
            <div key={index} className="flex items-center gap-2">
              <Select
                aria-label="Identifier type"
                className="w-40 shrink-0"
                value={item.kind}
                onChange={(e) => update(index, { kind: e.target.value as IdentifierKind })}
              >
                {(Object.keys(KIND_LABELS) as IdentifierKind[]).map((k) => (
                  <option key={k} value={k}>
                    {t(KIND_LABELS[k])}
                  </option>
                ))}
              </Select>
              <TextInput
                aria-label="Identifier value"
                value={item.value}
                autoComplete="off"
                onChange={(e) => update(index, { value: e.target.value })}
                placeholder={item.kind === "email" ? "name@example.com" : ""}
              />
              <IconButton
                label="Remove identifier"
                onClick={() => setIdentifiers((l) => l.filter((_, i) => i !== index))}
                disabled={identifiers.length === 1}
              >
                <Trash2 className="h-4 w-4" />
              </IconButton>
            </div>
          ))}
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setIdentifiers((l) => [...l, { kind: "phone", value: "" }])}
            disabled={identifiers.length >= 20}
          >
            <Plus className="h-3.5 w-3.5" />
            {t("Add identifier")}
          </Button>
        </div>
      )}

      {step === "findings" && request && (
        <div className="space-y-3">
          <FindingsList request={request} />
          <Checkbox
            checked={confirmed}
            onChange={(e) => setConfirmed(e.target.checked)}
            label="I understand that erasure is irreversible. Classes under a legal hold are kept."
          />
        </div>
      )}

      {step === "certificate" && request?.certificate && <CertificateView request={request} />}
    </Dialog>
  );
}

function FindingsList({ request }: { request: ErasureRequest }) {
  const { t } = useI18n();
  return (
    <ul className="divide-y divide-border/60 rounded-md border border-border text-sm">
      {Object.entries(request.findings).map(([name, f]) => (
        <li key={name} className="px-3 py-2">
          <div className="flex items-center justify-between gap-3">
            <span className="text-foreground">{t(classLabel(name))}</span>
            <span className="flex items-center gap-2">
              {f.legal_hold && <Badge tone="warn">Legal hold</Badge>}
              {f.count > 0 && (
                <Badge tone="neutral">{f.action === "redact" ? "Redact" : "Delete"}</Badge>
              )}
              <span className="w-10 text-right tabular-nums text-foreground">{f.count}</span>
            </span>
          </div>
          {f.fields.length > 0 && (
            <p className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
              {f.fields.slice(0, 6).join(", ")}
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}

function CertificateView({ request }: { request: ErasureRequest }) {
  const { t } = useI18n();
  const cert = request.certificate;
  if (!cert) return null;
  return (
    <div className="space-y-3 text-sm">
      <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-xs">
        <dt className="text-muted-foreground">{t("Certificate")}</dt>
        <dd className="font-mono text-foreground">{cert.certificate_id}</dd>
        <dt className="text-muted-foreground">{t("Issued")}</dt>
        <dd className="text-foreground">{formatTime(cert.issued_at)}</dd>
        <dt className="text-muted-foreground">{t("Operator")}</dt>
        <dd className="text-foreground">{cert.operator ?? "-"}</dd>
        <dt className="text-muted-foreground">{t("Items erased")}</dt>
        <dd className="tabular-nums text-foreground">{cert.total_erased}</dd>
        <dt className="text-muted-foreground">SHA-256</dt>
        <dd className="truncate font-mono text-foreground">{cert.sha256}</dd>
      </dl>
      <ul className="divide-y divide-border/60 rounded-md border border-border">
        {cert.classes.map((line) => (
          <li key={line.name} className="flex items-center justify-between px-3 py-2">
            <span className="text-foreground">{t(classLabel(line.name))}</span>
            <span className="tabular-nums text-foreground">
              {t("{erased} of {found} erased", { erased: line.erased, found: line.found })}
            </span>
          </li>
        ))}
      </ul>
      {(cert.incomplete_search ?? []).length > 0 && (
        <Alert tone="warn">
          {t(
            "Search capped for {classes}: not every match was erased. Search again to erase the rest.",
            {
              classes: (cert.incomplete_search ?? []).map((n) => t(classLabel(n))).join(", "),
            },
          )}
        </Alert>
      )}
      {cert.retained_under_legal_hold.length > 0 && (
        <Alert tone="warn">
          {t("Retained under legal hold: {classes}", {
            classes: cert.retained_under_legal_hold.map((n) => t(classLabel(n))).join(", "),
          })}
        </Alert>
      )}
    </div>
  );
}
