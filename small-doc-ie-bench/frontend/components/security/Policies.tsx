"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Plus, ShieldCheck, Trash2, X } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { Table, type Column } from "../patterns/Table";
import { Toolbar } from "../patterns/Toolbar";
import { ResultLine } from "../patterns/ResultLine";
import {
  Alert,
  Badge,
  type BadgeTone,
  Button,
  Card,
  Checkbox,
  Dialog,
  Field,
  Segmented,
  Select,
  Sheet,
  TextArea,
  TextInput,
} from "../ui";
import { useToast } from "../Toast";
import { useI18n } from "@/lib/i18n";
import { listApiKeys, type ApiKeyView } from "@/lib/api/apiKeys";
import {
  createPolicy,
  deletePolicy,
  emptyPolicy,
  getEffectivePolicy,
  getPolicyCatalog,
  listPolicies,
  simulateDraft,
  updatePolicy,
  type CheckAction,
  type EffectivePolicy,
  type PiiMode,
  type PiiOperator,
  type PolicyCatalog,
  type PolicyDecision,
  type PolicySpec,
  type PolicyView,
} from "@/lib/api/security_policies";
import { classifierDeployments, getGuardrailModels } from "@/lib/api/security_guardrails";

/** Checks scored by the guardrails layer (heuristics, plus the classifier model). */
const SCORED_CHECKS = new Set(["prompt_injection", "jailbreak"]);

const FALLBACK_CATALOG: PolicyCatalog = {
  checks: [
    { name: "secrets", kind: "builtin", description: "" },
    { name: "pii", kind: "builtin", description: "" },
  ],
  pii_types: ["EMAIL", "IBAN", "CREDIT_CARD", "NATIONAL_ID", "PHONE", "IP_ADDRESS"],
  pii_operators: ["replace", "mask", "redact", "hash"],
};

const MODE_LABEL: Record<PiiMode, string> = {
  none: "Off",
  detect: "Detect",
  anonymize: "Anonymize",
};

const ACTION_LABEL: Record<PolicyDecision["action"], string> = {
  allow: "Allowed",
  flag: "Flagged",
  block: "Blocked",
};

const MATCH_LABEL: Record<NonNullable<EffectivePolicy["matched_by"]>, string> = {
  key: "explicit key",
  label: "key label",
  default: "tenant default",
};

const DECISION_TONE: Record<PolicyDecision["action"], BadgeTone> = {
  allow: "ok",
  flag: "warn",
  block: "err",
};

/** Editor state: the spec plus the free-text list fields as typed. */
export interface PolicyDraft {
  spec: PolicySpec;
  labels: string;
  surfaces: string;
  models: string;
  maxChars: string;
  keyIds: string;
}

function splitList(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function toDraft(spec: PolicySpec): PolicyDraft {
  return {
    spec,
    labels: spec.applies_to.labels.join(", "),
    surfaces: spec.applies_to.surfaces.join(", "),
    models: spec.allowed_models.join(", "),
    maxChars: spec.max_input_chars == null ? "" : String(spec.max_input_chars),
    keyIds: spec.applies_to.key_ids.join(", "),
  };
}

export function fromDraft(draft: PolicyDraft, pickedKeys?: string[]): PolicySpec {
  const max = Number.parseInt(draft.maxChars, 10);
  return {
    ...draft.spec,
    name: draft.spec.name.trim(),
    guard_model: draft.spec.guard_model?.trim() || null,
    classifier_model: draft.spec.classifier_model?.trim() || null,
    applies_to: {
      ...draft.spec.applies_to,
      key_ids: pickedKeys ?? splitList(draft.keyIds),
      labels: splitList(draft.labels),
      surfaces: splitList(draft.surfaces),
    },
    allowed_models: splitList(draft.models),
    max_input_chars: Number.isFinite(max) && max > 0 ? max : null,
  };
}

function specOf(view: PolicyView): PolicySpec {
  const { id: _id, tenant_id: _t, created_at: _c, updated_at: _u, ...spec } = view;
  return spec;
}

export function Policies({ active }: { active: boolean }) {
  const { t } = useI18n();
  const { toast } = useToast();
  const [policies, setPolicies] = useState<PolicyView[] | null>(null);
  const [scopedTo, setScopedTo] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [catalog, setCatalog] = useState<PolicyCatalog>(FALLBACK_CATALOG);
  const [keys, setKeys] = useState<ApiKeyView[] | null>(null);
  const [filter, setFilter] = useState("");
  const [editing, setEditing] = useState<PolicyView | "new" | null>(null);

  const reload = useCallback(async () => {
    setLoading(true);
    try {
      const result = await listPolicies();
      setPolicies(result.policies);
      setScopedTo(result.scoped_to);
      setLoadError(null);
    } catch (error) {
      setLoadError(error);
      setPolicies([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    void reload();
    void getPolicyCatalog()
      .then(setCatalog)
      .catch(() => setCatalog(FALLBACK_CATALOG));
    void listApiKeys()
      .then((result) => setKeys(result.keys.filter((key) => !key.revoked)))
      .catch(() => setKeys(null));
  }, [active, reload]);

  const keyLabel = useMemo(() => {
    const map = new Map<string, string>();
    for (const key of keys ?? []) map.set(key.id, key.label || key.prefix);
    return map;
  }, [keys]);

  const shown = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    if (!policies || !needle) return policies;
    return policies.filter(
      (row) =>
        row.name.toLowerCase().includes(needle) ||
        row.description.toLowerCase().includes(needle),
    );
  }, [policies, filter]);

  const columns: Column<PolicyView>[] = [
    {
      key: "name",
      header: "Policy",
      sortAccessor: (row) => row.name,
      render: (row) => (
        <div className="min-w-0">
          <div className="font-medium text-foreground">{row.name}</div>
          {row.description && (
            <div className="truncate text-xs text-muted-foreground">{row.description}</div>
          )}
        </div>
      ),
    },
    {
      key: "applies",
      header: "Applies to",
      render: (row) => (
        <div className="flex flex-wrap gap-1">
          {row.applies_to.default && <Badge tone="info">Default</Badge>}
          {row.applies_to.key_ids.map((id) => (
            <Badge key={id}>{keyLabel.get(id) ?? id.slice(0, 8)}</Badge>
          ))}
          {row.applies_to.labels.map((label) => (
            <Badge key={label}>{label}</Badge>
          ))}
          {!row.applies_to.default &&
            !row.applies_to.key_ids.length &&
            !row.applies_to.labels.length && (
              <span className="text-xs text-muted-foreground">{t("Nothing")}</span>
            )}
        </div>
      ),
    },
    {
      key: "checks",
      header: "Checks",
      render: (row) =>
        row.checks.length ? (
          <span className="text-xs text-foreground">
            {row.checks.map((c) => `${c.guardrail} (${t(c.action === "block" ? "Block" : "Flag")})`).join(", ")}
          </span>
        ) : (
          <span className="text-xs text-muted-foreground">{t("None")}</span>
        ),
    },
    {
      key: "pii",
      header: "PII",
      render: (row) => (
        <Badge tone={row.pii.mode === "none" ? "neutral" : "info"}>{MODE_LABEL[row.pii.mode]}</Badge>
      ),
    },
    {
      key: "models",
      header: "Models",
      render: (row) => (
        <span className="text-xs text-muted-foreground">
          {row.allowed_models.length ? row.allowed_models.join(", ") : t("Any")}
        </span>
      ),
    },
    {
      key: "status",
      header: "Status",
      sortAccessor: (row) => (row.enabled ? 0 : 1),
      render: (row) => (
        <Badge tone={row.enabled ? "ok" : "neutral"}>
          {row.enabled ? "Enabled" : "Disabled"}
        </Badge>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="Policies"
        subtitle="Security rules applied automatically per API key: guardrail checks, PII handling, allowed models and limits."
        actions={
          <Button onClick={() => setEditing("new")}>
            <Plus className="h-4 w-4" />
            {t("New policy")}
          </Button>
        }
      />
      {scopedTo && (
        <Alert tone="info" className="mb-3">
          {t("Showing the policies of {tenant}.", { tenant: scopedTo })}
        </Alert>
      )}
      <Toolbar onReset={() => setFilter("")} resetDisabled={!filter}>
        <TextInput
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Search policies"
          aria-label="Search policies"
          className="h-8 w-56 text-xs"
        />
      </Toolbar>
      <ResultLine
        shown={shown?.length ?? 0}
        total={policies?.length ?? 0}
        noun="policies"
        onFetch={() => void reload()}
        fetching={loading}
      />
      <Table
        columns={columns}
        rows={shown}
        getRowKey={(row) => row.id}
        loading={loading && policies === null}
        error={loadError}
        emptyLabel="No policies yet"
        emptyDescription="Create a policy to decide which checks, PII handling and models apply to each API key."
        emptyIcon={<ShieldCheck className="h-5 w-5" />}
        onRowClick={(row) => setEditing(row)}
      />
      <EffectiveLookup keys={keys} />
      <Sheet open={editing !== null} onClose={() => setEditing(null)}>
        {editing !== null && (
          <PolicyEditor
            key={editing === "new" ? "new" : editing.id}
            policy={editing === "new" ? null : editing}
            catalog={catalog}
            keys={keys}
            showTenant={scopedTo === null}
            onClose={() => setEditing(null)}
            onSaved={(message) => {
              toast({ title: t(message), tone: "success" });
              setEditing(null);
              void reload();
            }}
          />
        )}
      </Sheet>
    </div>
  );
}

function EffectiveLookup({ keys }: { keys: ApiKeyView[] | null }) {
  const { t } = useI18n();
  const [keyId, setKeyId] = useState("");
  const [result, setResult] = useState<EffectivePolicy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function lookup() {
    setBusy(true);
    setError(null);
    try {
      setResult(await getEffectivePolicy(keyId.trim() || undefined));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card
      className="mt-6"
      title="Effective policy"
      subtitle="Which policy governs a key, and why: an explicit key beats a label pattern, which beats the default."
    >
      <div className="flex flex-wrap items-end gap-2">
        <Field label="API key" className="w-72">
          {keys ? (
            <Select value={keyId} onChange={(e) => setKeyId(e.target.value)} aria-label="API key">
              <option value="">{t("No key (tenant default)")}</option>
              {keys.map((key) => (
                <option key={key.id} value={key.id}>
                  {`${key.label || key.prefix} (${key.prefix})`}
                </option>
              ))}
            </Select>
          ) : (
            <TextInput
              value={keyId}
              onChange={(e) => setKeyId(e.target.value)}
              placeholder="Key id"
              aria-label="API key"
            />
          )}
        </Field>
        <Button variant="secondary" onClick={() => void lookup()} loading={busy}>
          {t("Resolve")}
        </Button>
      </div>
      {error && <Alert className="mt-3">{error}</Alert>}
      {result && (
        <p className="mt-3 text-sm text-foreground" data-testid="effective-result">
          {result.policy
            ? t("{policy} applies (matched by {how}).", {
                policy: result.policy.name,
                how: result.matched_by ? t(MATCH_LABEL[result.matched_by]) : "",
              })
            : t("No policy applies: requests pass unchecked.")}
        </p>
      )}
    </Card>
  );
}

function PolicyEditor({
  policy,
  catalog,
  keys,
  showTenant,
  onClose,
  onSaved,
}: {
  policy: PolicyView | null;
  catalog: PolicyCatalog;
  keys: ApiKeyView[] | null;
  showTenant: boolean;
  onClose: () => void;
  onSaved: (message: string) => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState<PolicyDraft>(() =>
    toDraft(policy ? specOf(policy) : emptyPolicy()),
  );
  const [picked, setPicked] = useState<string[]>(policy?.applies_to.key_ids ?? []);
  const [tenantId, setTenantId] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [classifiers, setClassifiers] = useState<string[]>([]);

  useEffect(() => {
    let live = true;
    getGuardrailModels()
      .then((models) => live && setClassifiers(classifierDeployments(models)))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);

  const spec = draft.spec;
  const setSpec = (patch: Partial<PolicySpec>) =>
    setDraft((d) => ({ ...d, spec: { ...d.spec, ...patch } }));
  const setPii = (patch: Partial<PolicySpec["pii"]>) =>
    setDraft((d) => ({ ...d, spec: { ...d.spec, pii: { ...d.spec.pii, ...patch } } }));
  const build = () => fromDraft(draft, keys ? picked : undefined);

  async function save() {
    setSaving(true);
    setError(null);
    try {
      if (policy) {
        await updatePolicy(policy.id, build());
        onSaved("Policy saved");
      } else {
        await createPolicy(build(), tenantId.trim() || undefined);
        onSaved("Policy created");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  async function remove() {
    if (!policy) return;
    setSaving(true);
    try {
      await deletePolicy(policy.id);
      onSaved("Policy deleted");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setSaving(false);
      setConfirmDelete(false);
    }
  }

  const checkNames = catalog.checks.map((c) => c.name);
  const encoderChecks = new Set(
    catalog.checks.filter((c) => c.kind === "encoder").map((c) => c.name),
  );
  const needsGuard =
    spec.checks.some((c) => encoderChecks.has(c.guardrail)) && !spec.guard_model?.trim();
  const classifier = spec.classifier_model ?? "";
  const classifierOptions =
    classifier && !classifiers.includes(classifier) ? [classifier, ...classifiers] : classifiers;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-base font-semibold text-foreground">
          {policy ? t("Edit policy") : t("New policy")}
        </h2>
        <p className="mt-0.5 text-xs text-muted-foreground">
          {t("Changes apply on the next request; nothing is cached.")}
        </p>
      </div>

      <Section title="General">
        <Field label="Name" htmlFor="policy-name" required hint="Lowercase letters, digits, - _ .">
          <TextInput
            id="policy-name"
            value={spec.name}
            onChange={(e) => setSpec({ name: e.target.value })}
            placeholder="finance-strict"
          />
        </Field>
        <Field label="Description" htmlFor="policy-description">
          <TextInput
            id="policy-description"
            value={spec.description}
            onChange={(e) => setSpec({ description: e.target.value })}
          />
        </Field>
        {showTenant && !policy && (
          <Field label="Tenant" htmlFor="policy-tenant" hint="Leave empty to use the tenant of the picked keys, or your own.">
            <TextInput
              id="policy-tenant"
              value={tenantId}
              onChange={(e) => setTenantId(e.target.value)}
            />
          </Field>
        )}
        <div className="flex items-center gap-6">
          <Checkbox
            label="Enabled"
            checked={spec.enabled}
            onChange={(e) => setSpec({ enabled: e.target.checked })}
          />
          <Field label="Priority" htmlFor="policy-priority" className="w-28">
            <TextInput
              id="policy-priority"
              type="number"
              value={spec.priority}
              onChange={(e) => setSpec({ priority: Number(e.target.value) || 0 })}
            />
          </Field>
        </div>
      </Section>

      <Section title="Applies to">
        <Checkbox
          label="Default for every key of the tenant"
          checked={spec.applies_to.default}
          onChange={(e) =>
            setSpec({ applies_to: { ...spec.applies_to, default: e.target.checked } })
          }
        />
        {keys ? (
          <Field label="API keys">
            {keys.length === 0 ? (
              <p className="text-xs text-muted-foreground">{t("No active API keys.")}</p>
            ) : (
              <div className="max-h-40 space-y-1.5 overflow-y-auto rounded-md border border-border p-2">
                {keys.map((key) => (
                  <Checkbox
                    key={key.id}
                    label={`${key.label || key.prefix} · ${key.prefix}`}
                    checked={picked.includes(key.id)}
                    onChange={(e) =>
                      setPicked((list) =>
                        e.target.checked ? [...list, key.id] : list.filter((id) => id !== key.id),
                      )
                    }
                  />
                ))}
              </div>
            )}
          </Field>
        ) : (
          <Field label="API key ids" htmlFor="policy-keys" hint="Comma-separated.">
            <TextInput
              id="policy-keys"
              value={draft.keyIds}
              onChange={(e) => setDraft({ ...draft, keyIds: e.target.value })}
            />
          </Field>
        )}
        <Field
          label="Key label patterns"
          htmlFor="policy-labels"
          hint="Globs such as ci-* or prod-*."
        >
          <TextInput
            id="policy-labels"
            value={draft.labels}
            onChange={(e) => setDraft({ ...draft, labels: e.target.value })}
          />
        </Field>
        <Field
          label="Surfaces"
          htmlFor="policy-surfaces"
          hint="Empty = every surface (chat, extract, embed...)."
        >
          <TextInput
            id="policy-surfaces"
            value={draft.surfaces}
            onChange={(e) => setDraft({ ...draft, surfaces: e.target.value })}
          />
        </Field>
      </Section>

      <Section title="Guardrail checks">
        {spec.checks.length === 0 && (
          <p className="text-xs text-muted-foreground">
            {t("No checks: inputs are not screened.")}
          </p>
        )}
        {spec.checks.map((check, index) => (
          <div key={index} className="flex items-center gap-2">
            <Select
              aria-label="Guardrail"
              value={check.guardrail}
              onChange={(e) =>
                setSpec({
                  checks: spec.checks.map((c, i) =>
                    i === index ? { ...c, guardrail: e.target.value } : c,
                  ),
                })
              }
              className="h-8 flex-1 text-xs"
            >
              {(checkNames.includes(check.guardrail)
                ? checkNames
                : [check.guardrail, ...checkNames]
              ).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </Select>
            <Segmented<CheckAction>
              value={check.action}
              onChange={(action) =>
                setSpec({
                  checks: spec.checks.map((c, i) => (i === index ? { ...c, action } : c)),
                })
              }
              options={[
                { value: "flag", label: "Flag" },
                { value: "block", label: "Block" },
              ]}
            />
            {SCORED_CHECKS.has(check.guardrail) && (
              <Select
                aria-label="Fires from"
                value={check.min_verdict ?? "flag"}
                onChange={(e) =>
                  setSpec({
                    checks: spec.checks.map((c, i) =>
                      i === index ? { ...c, min_verdict: e.target.value as CheckAction } : c,
                    ),
                  })
                }
                className="h-8 w-40 text-xs"
              >
                <option value="flag">{t("From the flag score")}</option>
                <option value="block">{t("From the block score")}</option>
              </Select>
            )}
            <Button
              variant="ghost"
              size="sm"
              aria-label="Remove check"
              onClick={() => setSpec({ checks: spec.checks.filter((_, i) => i !== index) })}
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          </div>
        ))}
        <Button
          variant="secondary"
          size="sm"
          onClick={() =>
            setSpec({
              checks: [...spec.checks, { guardrail: checkNames[0] ?? "secrets", action: "flag" }],
            })
          }
        >
          <Plus className="h-3.5 w-3.5" />
          {t("Add check")}
        </Button>
        <Field
          label="Guard model"
          htmlFor="policy-guard"
          hint="Encoder deployment for moderation checks and higher-recall PII."
        >
          <TextInput
            id="policy-guard"
            value={spec.guard_model ?? ""}
            onChange={(e) => setSpec({ guard_model: e.target.value })}
            placeholder="gliner-multi-pii"
          />
        </Field>
        <Field
          label="Classifier model"
          htmlFor="policy-classifier"
          hint="Deployed text classifier scoring prompt_injection and jailbreak on top of the heuristics. If it is unavailable, requests are blocked."
        >
          <Select
            id="policy-classifier"
            value={classifier}
            onChange={(e) => setSpec({ classifier_model: e.target.value || null })}
          >
            <option value="">{t("Heuristics only")}</option>
            {classifierOptions.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </Select>
        </Field>
        {needsGuard && (
          <Alert tone="warn">
            {t(
              "Moderation checks need a guard model; without one a blocking check blocks every request.",
            )}
          </Alert>
        )}
      </Section>

      <Section title="PII handling">
        <Segmented<PiiMode>
          value={spec.pii.mode}
          onChange={(mode) => setPii({ mode })}
          options={[
            { value: "none", label: "Off" },
            { value: "detect", label: "Detect" },
            { value: "anonymize", label: "Anonymize" },
          ]}
        />
        {spec.pii.mode === "detect" && (
          <Field label="On detection">
            <Segmented<CheckAction>
              value={spec.pii.action}
              onChange={(action) => setPii({ action })}
              options={[
                { value: "flag", label: "Flag" },
                { value: "block", label: "Block" },
              ]}
            />
          </Field>
        )}
        {spec.pii.mode !== "none" && (
          <div className="space-y-1.5">
            <p className="text-xs text-muted-foreground">
              {t("Types to look for (none ticked = all).")}
            </p>
            {catalog.pii_types.map((type) => (
              <div key={type} className="flex items-center justify-between gap-3">
                <Checkbox
                  label={type}
                  checked={spec.pii.entities.includes(type)}
                  onChange={(e) =>
                    setPii({
                      entities: e.target.checked
                        ? [...spec.pii.entities, type]
                        : spec.pii.entities.filter((x) => x !== type),
                    })
                  }
                />
                {spec.pii.mode === "anonymize" && (
                  <Select
                    aria-label={t("Operator for {type}", { type })}
                    value={spec.pii.operators[type] ?? "replace"}
                    onChange={(e) =>
                      setPii({
                        operators: {
                          ...spec.pii.operators,
                          [type]: e.target.value as PiiOperator,
                        },
                      })
                    }
                    className="h-8 w-32 text-xs"
                  >
                    {catalog.pii_operators.map((op) => (
                      <option key={op} value={op}>
                        {op}
                      </option>
                    ))}
                  </Select>
                )}
              </div>
            ))}
          </div>
        )}
      </Section>

      <Section title="Models and limits">
        <Field
          label="Allowed models"
          htmlFor="policy-models"
          hint="Globs such as lfm2.5-*; empty = any model."
        >
          <TextInput
            id="policy-models"
            value={draft.models}
            onChange={(e) => setDraft({ ...draft, models: e.target.value })}
          />
        </Field>
        <Field label="Max input characters" htmlFor="policy-max" hint="Empty = no limit.">
          <TextInput
            id="policy-max"
            type="number"
            min={1}
            value={draft.maxChars}
            onChange={(e) => setDraft({ ...draft, maxChars: e.target.value })}
          />
        </Field>
        <Checkbox
          label="Retain request payloads in logs"
          checked={spec.retain_payloads}
          onChange={(e) => setSpec({ retain_payloads: e.target.checked })}
        />
      </Section>

      <Simulator build={build} />

      {error && <Alert>{error}</Alert>}
      <div className="flex items-center justify-between gap-2 border-t border-border pt-4">
        {policy ? (
          <Button variant="ghost" onClick={() => setConfirmDelete(true)} disabled={saving}>
            <Trash2 className="h-4 w-4" />
            {t("Delete")}
          </Button>
        ) : (
          <span />
        )}
        <div className="flex gap-2">
          <Button variant="secondary" onClick={onClose}>
            {t("Cancel")}
          </Button>
          <Button onClick={() => void save()} loading={saving} disabled={!spec.name.trim()}>
            {policy ? t("Save policy") : t("Create policy")}
          </Button>
        </div>
      </div>
      <Dialog
        open={confirmDelete}
        onClose={() => setConfirmDelete(false)}
        title="Delete policy?"
        subtitle={policy?.name}
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmDelete(false)}>
              {t("Cancel")}
            </Button>
            <Button variant="danger" onClick={() => void remove()} loading={saving}>
              {t("Delete")}
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted-foreground">
          {t("Keys it governed fall back to the next matching policy, or to none.")}
        </p>
      </Dialog>
    </div>
  );
}

function Simulator({ build }: { build: () => PolicySpec }) {
  const { t } = useI18n();
  const [text, setText] = useState("");
  const [model, setModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [decision, setDecision] = useState<PolicyDecision | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setDecision(await simulateDraft(build(), { text, model: model.trim() || undefined }));
    } catch (e) {
      setDecision(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Section title="Simulate">
      <p className="text-xs text-muted-foreground">
        {t("Test this draft on sample input before saving. Only the guard model, if set, is called.")}
      </p>
      <TextArea
        aria-label="Sample input"
        rows={4}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste a prompt or document text"
      />
      <div className="flex items-end gap-2">
        <Field label="Model" htmlFor="simulate-model" className="flex-1">
          <TextInput
            id="simulate-model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder="lfm2.5-350m"
          />
        </Field>
        <Button variant="secondary" onClick={() => void run()} loading={busy} disabled={!text}>
          {t("Run simulation")}
        </Button>
      </div>
      {error && <Alert>{error}</Alert>}
      {decision && <DecisionView decision={decision} />}
    </Section>
  );
}

function DecisionView({ decision }: { decision: PolicyDecision }) {
  const { t } = useI18n();
  const counts = Object.entries(decision.pii_counts);
  return (
    <div
      className="space-y-2 rounded-md border border-border bg-muted/20 p-3"
      data-testid="decision"
    >
      <div className="flex items-center gap-2">
        <Badge tone={DECISION_TONE[decision.action]}>{ACTION_LABEL[decision.action]}</Badge>
        {!decision.retain_payloads && (
          <span className="text-xs text-muted-foreground">{t("Payloads not retained")}</span>
        )}
      </div>
      {decision.findings.length > 0 && (
        <ul className="space-y-1 text-xs">
          {decision.findings.map((finding, index) => (
            <li key={index} className="flex items-start gap-2">
              <Badge tone={finding.action === "block" ? "err" : "warn"}>
                {finding.action === "block" ? "Block" : "Flag"}
              </Badge>
              <span className="text-foreground">{finding.message}</span>
            </li>
          ))}
        </ul>
      )}
      {counts.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {t("PII found")}: {counts.map(([type, n]) => `${type} ×${n}`).join(", ")}
        </p>
      )}
      {decision.unavailable_checks.length > 0 && (
        <p className="text-xs text-amber-600 dark:text-amber-400">
          {t("Not available on this server")}: {decision.unavailable_checks.join(", ")}
        </p>
      )}
      {decision.output_text && (
        <pre className="whitespace-pre-wrap break-words rounded border border-border bg-card p-2 text-xs text-foreground">
          {decision.output_text}
        </pre>
      )}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  const { t } = useI18n();
  return (
    <section className="space-y-3">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        {t(title)}
      </h3>
      {children}
    </section>
  );
}
