"use client";

import { useState } from "react";
import { Cloud, KeyRound, Mail, Pencil, Plug, Plus, Send, Trash2, Webhook } from "lucide-react";
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  Dialog,
  Field,
  IconButton,
  Segmented,
  Select,
  Sheet,
  TextArea,
  TextInput,
} from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { Table, type Column } from "../patterns/Table";
import { useToast } from "../Toast";
import { useAsync } from "@/lib/useAsync";
import { toUserMessage } from "@/lib/errors";
import { useI18n } from "@/lib/i18n";
import {
  createConnector,
  deleteConnector,
  listConnectors,
  listDeliveries,
  testConnector,
  updateConnector,
  type ConnectorKind,
  type ConnectorView,
  type DeliveryView,
} from "@/lib/api/workflow_connectors";

const KIND_LABEL: Record<ConnectorKind, string> = {
  webhook: "Webhook",
  s3: "S3 bucket",
  email: "Email",
};
const KIND_ICON: Record<ConnectorKind, typeof Webhook> = {
  webhook: Webhook,
  s3: Cloud,
  email: Mail,
};
const SECRET_FIELD: Record<ConnectorKind, string> = {
  webhook: "signing_secret",
  s3: "secret_access_key",
  email: "password",
};
const SECRET_LABEL: Record<ConnectorKind, string> = {
  webhook: "Signing secret",
  s3: "Secret access key",
  email: "SMTP password",
};

export interface Draft {
  name: string;
  kind: ConnectorKind;
  description: string;
  url: string;
  headers: string;
  max_attempts: string;
  timeout_seconds: string;
  bucket: string;
  endpoint_url: string;
  region: string;
  access_key_id: string;
  prefix: string;
  s3_format: string;
  host: string;
  port: string;
  security: string;
  username: string;
  from_address: string;
  to: string;
  subject: string;
  email_format: string;
  secret: string;
  clear_secret: boolean;
  authorization: string;
  clear_authorization: boolean;
}

export const EMPTY_DRAFT: Draft = {
  name: "",
  kind: "webhook",
  description: "",
  url: "",
  headers: "",
  max_attempts: "3",
  timeout_seconds: "10",
  bucket: "",
  endpoint_url: "",
  region: "",
  access_key_id: "",
  prefix: "{workflow}/{date}/{run_id}/",
  s3_format: "json",
  host: "",
  port: "587",
  security: "starttls",
  username: "",
  from_address: "",
  to: "",
  subject: "Workflow {workflow} results",
  email_format: "csv",
  secret: "",
  clear_secret: false,
  authorization: "",
  clear_authorization: false,
};

const str = (v: unknown, fallback = ""): string => (v == null ? fallback : String(v));
const orNull = (v: string): string | null => (v.trim() ? v.trim() : null);

export function toDraft(view: ConnectorView): Draft {
  const c = view.config;
  const headers = (c.headers ?? {}) as Record<string, string>;
  const base = { ...EMPTY_DRAFT, name: view.name, kind: view.kind, description: view.description };
  if (view.kind === "webhook") {
    return {
      ...base,
      url: str(c.url),
      headers: Object.entries(headers)
        .map(([k, v]) => `${k}: ${v}`)
        .join("\n"),
      max_attempts: str(c.max_attempts, base.max_attempts),
      timeout_seconds: str(c.timeout_seconds, base.timeout_seconds),
    };
  }
  if (view.kind === "s3") {
    return {
      ...base,
      bucket: str(c.bucket),
      endpoint_url: str(c.endpoint_url),
      region: str(c.region),
      access_key_id: str(c.access_key_id),
      prefix: str(c.prefix, base.prefix),
      s3_format: str(c.format, base.s3_format),
    };
  }
  return {
    ...base,
    host: str(c.host),
    port: str(c.port, base.port),
    security: str(c.security, base.security),
    username: str(c.username),
    from_address: str(c.from_address),
    to: Array.isArray(c.to) ? (c.to as string[]).join(", ") : "",
    subject: str(c.subject, base.subject),
    email_format: str(c.format, base.email_format),
  };
}

function parseHeaders(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split("\n")) {
    const at = line.indexOf(":");
    if (at <= 0) continue;
    out[line.slice(0, at).trim()] = line.slice(at + 1).trim();
  }
  return out;
}

/** Config + secrets for the API; a blank secret is omitted so the stored one is kept. */
export function fromDraft(d: Draft): {
  config: Record<string, unknown>;
  secrets: Record<string, string>;
} {
  let config: Record<string, unknown>;
  if (d.kind === "webhook") {
    config = {
      url: d.url.trim(),
      headers: parseHeaders(d.headers),
      max_attempts: Number(d.max_attempts) || 3,
      timeout_seconds: Number(d.timeout_seconds) || 10,
    };
  } else if (d.kind === "s3") {
    config = {
      bucket: d.bucket.trim(),
      endpoint_url: orNull(d.endpoint_url),
      region: orNull(d.region),
      access_key_id: orNull(d.access_key_id),
      prefix: d.prefix,
      format: d.s3_format,
    };
  } else {
    config = {
      host: d.host.trim(),
      port: Number(d.port) || 587,
      security: d.security,
      username: orNull(d.username),
      from_address: d.from_address.trim(),
      to: d.to
        .split(/[,;\n]/)
        .map((s) => s.trim())
        .filter(Boolean),
      subject: d.subject,
      format: d.email_format,
    };
  }
  const secrets: Record<string, string> = d.secret ? { [SECRET_FIELD[d.kind]]: d.secret } : {};
  if (d.kind === "webhook" && d.authorization) secrets.authorization = d.authorization;
  return { config, secrets };
}

export function targetOf(view: Pick<ConnectorView, "kind" | "config">): string {
  const c = view.config;
  if (view.kind === "webhook") {
    try {
      const u = new URL(str(c.url));
      return `${u.host}${u.pathname}`;
    } catch {
      return str(c.url);
    }
  }
  if (view.kind === "s3") return `s3://${str(c.bucket)}/${str(c.prefix)}`;
  return Array.isArray(c.to) ? (c.to as string[]).join(", ") : "";
}

function formatTime(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function StatusBadge({ status }: { status: string | null }) {
  if (!status) return <span className="text-xs text-muted-foreground">—</span>;
  return status === "succeeded" ? <Badge tone="ok">Delivered</Badge> : <Badge tone="err">Not delivered</Badge>;
}

function KindBadge({ kind }: { kind: ConnectorKind }) {
  const Icon = KIND_ICON[kind];
  return (
    <Badge>
      <Icon className="h-3 w-3" />
      {KIND_LABEL[kind]}
    </Badge>
  );
}

export function Connectors({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const { toast } = useToast();
  const list = useAsync("workflow-connectors", listConnectors);
  const log = useAsync("workflow-connector-deliveries", () => listDeliveries());
  const [editing, setEditing] = useState<ConnectorView | "new" | null>(null);
  const [testing, setTesting] = useState<string | null>(null);
  const [removing, setRemoving] = useState<ConnectorView | null>(null);
  const [busyDelete, setBusyDelete] = useState(false);

  const connectors = list.data?.connectors ?? null;
  const encryptionOff = list.data != null && !list.data.encryption_configured;

  async function runTest(name: string) {
    setTesting(name);
    try {
      const out = await testConnector(name);
      if (out.status === "succeeded") {
        toast({
          tone: "success",
          title: t("Test delivery to {name} succeeded", { name }),
          description: out.target,
        });
      } else {
        toast({ tone: "error", title: t("Test delivery failed"), description: out.error ?? "" });
      }
    } catch (err) {
      toast({ tone: "error", title: t("Test delivery failed"), description: toUserMessage(err) });
    } finally {
      setTesting(null);
      list.reload();
      log.reload();
    }
  }

  async function confirmDelete() {
    if (!removing) return;
    setBusyDelete(true);
    try {
      await deleteConnector(removing.name);
      toast({ tone: "success", title: t("Connector {name} deleted", { name: removing.name }) });
      setRemoving(null);
      list.reload();
    } catch (err) {
      toast({ tone: "error", title: toUserMessage(err) });
    } finally {
      setBusyDelete(false);
    }
  }

  const columns: Column<ConnectorView>[] = [
    {
      key: "name",
      header: "Name",
      sortAccessor: (r) => r.name,
      render: (r) => (
        <div className="min-w-0">
          <div className="font-medium text-foreground">{r.name}</div>
          {r.description && (
            <div className="truncate text-xs text-muted-foreground">{r.description}</div>
          )}
        </div>
      ),
    },
    {
      key: "kind",
      header: "Kind",
      sortAccessor: (r) => r.kind,
      render: (r) => <KindBadge kind={r.kind} />,
    },
    {
      key: "target",
      header: "Destination",
      render: (r) => (
        <span className="font-mono text-xs text-muted-foreground">{targetOf(r)}</span>
      ),
    },
    {
      key: "secret",
      header: "Credentials",
      render: (r) =>
        r.secrets_set.length ? (
          <Badge tone="info">
            <KeyRound className="h-3 w-3" />
            Stored
          </Badge>
        ) : (
          <span className="text-xs text-muted-foreground">—</span>
        ),
    },
    {
      key: "last",
      header: "Last delivery",
      sortAccessor: (r) => r.last_delivery_at,
      render: (r) => (
        <div className="flex items-center gap-2">
          <StatusBadge status={r.last_status} />
          {r.last_delivery_at && (
            <span className="text-xs text-muted-foreground">
              {formatTime(r.last_delivery_at)}
            </span>
          )}
        </div>
      ),
    },
    {
      key: "actions",
      header: "",
      className: "w-px whitespace-nowrap text-right",
      render: (r) => (
        <div className="flex items-center justify-end gap-1.5">
          <Button
            size="sm"
            variant="secondary"
            loading={testing === r.name}
            onClick={() => void runTest(r.name)}
            aria-label={t("Send a test to {name}", { name: r.name })}
          >
            {testing !== r.name && <Send className="h-3.5 w-3.5" />}
            Send test
          </Button>
          <IconButton label={t("Edit {name}", { name: r.name })} onClick={() => setEditing(r)}>
            <Pencil className="h-4 w-4" />
          </IconButton>
          <IconButton
            label={t("Delete {name}", { name: r.name })}
            onClick={() => setRemoving(r)}
          >
            <Trash2 className="h-4 w-4" />
          </IconButton>
        </div>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="Connectors"
        subtitle="Send workflow results to webhooks, buckets and email."
        actions={
          <Button onClick={() => setEditing("new")}>
            <Plus className="h-4 w-4" />
            New connector
          </Button>
        }
      />
      {encryptionOff && (
        <Alert tone="warn" className="mb-4">
          Set API_KEY_ENCRYPTION_KEY on the server to store connector credentials. Connectors
          without a secret still work.
        </Alert>
      )}
      <Table
        columns={columns}
        rows={connectors}
        getRowKey={(r) => r.name}
        loading={list.loading}
        error={list.error}
        emptyLabel="No connectors yet"
        emptyDescription="Add a webhook, an S3 bucket or an email recipient, then use it in a workflow's deliver step."
        emptyIcon={<Plug className="h-5 w-5" />}
      />
      <Card
        className="mt-6"
        title="Recent deliveries"
        subtitle="Every test and workflow delivery, newest first. Payloads are not stored, only their size and hash."
      >
        <DeliveriesTable rows={log.data} loading={log.loading} error={log.error} />
      </Card>
      <ConnectorSheet
        target={editing}
        encryptionOff={encryptionOff}
        templateVariables={list.data?.template_variables ?? []}
        onClose={() => setEditing(null)}
        onSaved={() => {
          setEditing(null);
          list.reload();
        }}
      />
      <Dialog
        open={removing != null}
        onClose={() => setRemoving(null)}
        title="Delete connector"
        subtitle={removing?.name}
        footer={
          <>
            <Button variant="secondary" onClick={() => setRemoving(null)}>
              Cancel
            </Button>
            <Button variant="danger" loading={busyDelete} onClick={() => void confirmDelete()}>
              Delete
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted-foreground">
          {t("Workflows that deliver to this connector will fail until it is recreated.")}
        </p>
      </Dialog>
    </div>
  );
}

function DeliveriesTable({
  rows,
  loading,
  error,
}: {
  rows: DeliveryView[] | null;
  loading: boolean;
  error: unknown;
}) {
  const columns: Column<DeliveryView>[] = [
    {
      key: "time",
      header: "Sent at",
      sortAccessor: (r) => r.created_at,
      render: (r) => <span className="whitespace-nowrap text-xs">{formatTime(r.created_at)}</span>,
    },
    {
      key: "connector",
      header: "Connector",
      sortAccessor: (r) => r.connector,
      render: (r) => (
        <div className="flex items-center gap-2">
          <span className="font-medium">{r.connector}</span>
          {r.test && <Badge>Test run</Badge>}
        </div>
      ),
    },
    {
      key: "source",
      header: "Source",
      render: (r) => (
        <span className="text-xs text-muted-foreground">
          {[r.workflow, r.run_id, r.step_id].filter(Boolean).join(" · ") || "—"}
        </span>
      ),
    },
    {
      key: "status",
      header: "Status",
      sortAccessor: (r) => r.status,
      render: (r) => <StatusBadge status={r.status} />,
    },
    {
      key: "target",
      header: "Destination",
      render: (r) => (
        <div className="max-w-xs">
          <div className="truncate font-mono text-xs text-muted-foreground">{r.target || "—"}</div>
          {r.error && (
            <div className="truncate text-xs text-rose-600 dark:text-rose-400" title={r.error}>
              {r.error}
            </div>
          )}
        </div>
      ),
    },
    {
      key: "attempts",
      header: "Attempts",
      render: (r) => (
        <span className="text-xs">
          {r.attempts}
          {r.response_status != null && (
            <span className="text-muted-foreground"> · HTTP {r.response_status}</span>
          )}
        </span>
      ),
    },
    {
      key: "size",
      header: "Size",
      render: (r) => <span className="text-xs">{formatBytes(r.bytes)}</span>,
    },
    {
      key: "duration",
      header: "Duration",
      sortAccessor: (r) => r.duration_ms,
      render: (r) => <span className="text-xs">{r.duration_ms} ms</span>,
    },
  ];
  return (
    <Table
      columns={columns}
      rows={rows}
      getRowKey={(r) => r.id}
      loading={loading}
      error={error}
      emptyLabel="No deliveries yet"
      emptyDescription="Use Send test on a connector, or run a workflow with a deliver step."
      emptyIcon={<Send className="h-5 w-5" />}
    />
  );
}

function ConnectorSheet({
  target,
  encryptionOff,
  templateVariables,
  onClose,
  onSaved,
}: {
  target: ConnectorView | "new" | null;
  encryptionOff: boolean;
  templateVariables: string[];
  onClose: () => void;
  onSaved: () => void;
}) {
  const existing = target != null && target !== "new" ? target : null;
  const formKey = existing ? `edit:${existing.name}:${existing.updated_at}` : "new";
  return (
    <Sheet open={target != null} onClose={onClose}>
      {target != null && (
        <ConnectorForm
          key={formKey}
          existing={existing}
          encryptionOff={encryptionOff}
          templateVariables={templateVariables}
          onCancel={onClose}
          onSaved={onSaved}
        />
      )}
    </Sheet>
  );
}

export function ConnectorForm({
  existing,
  encryptionOff,
  templateVariables,
  onCancel,
  onSaved,
}: {
  existing: ConnectorView | null;
  encryptionOff: boolean;
  templateVariables: string[];
  onCancel: () => void;
  onSaved: () => void;
}) {
  const { t } = useI18n();
  const { toast } = useToast();
  const [draft, setDraft] = useState<Draft>(() => (existing ? toDraft(existing) : EMPTY_DRAFT));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof Draft>(k: K, v: Draft[K]) => setDraft((d) => ({ ...d, [k]: v }));
  const secretField = SECRET_FIELD[draft.kind];
  const secretStored = existing?.secrets_set.includes(secretField) ?? false;
  const authStored = existing?.secrets_set.includes("authorization") ?? false;
  const varsHint = templateVariables.length
    ? `${t("Variables")}: ${templateVariables.map((v) => `{${v}}`).join(" ")}`
    : undefined;

  async function save() {
    setSaving(true);
    setError(null);
    const { config, secrets } = fromDraft(draft);
    try {
      if (existing) {
        await updateConnector(existing.name, {
          description: draft.description,
          config,
          secrets,
          clear_secrets: [
            ...(draft.clear_secret && !draft.secret ? [secretField] : []),
            ...(draft.clear_authorization && !draft.authorization ? ["authorization"] : []),
          ],
        });
        toast({ tone: "success", title: t("Connector {name} updated", { name: existing.name }) });
      } else {
        const name = draft.name.trim();
        await createConnector({ name, kind: draft.kind, description: draft.description, config, secrets });
        toast({ tone: "success", title: t("Connector {name} created", { name }) });
      }
      onSaved();
    } catch (err) {
      setError(toUserMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const text = (key: keyof Draft, id: string, props: Record<string, unknown> = {}) => (
    <TextInput
      id={id}
      value={String(draft[key])}
      onChange={(e) => set(key, e.target.value as never)}
      {...props}
    />
  );

  return (
    <form
      className="space-y-5"
      onSubmit={(e) => {
        e.preventDefault();
        void save();
      }}
    >
      <div>
        <h2 className="text-lg font-semibold text-foreground">
          {existing ? t("Edit connector") : t("New connector")}
        </h2>
        <p className="mt-0.5 text-sm text-muted-foreground">
          {t("Credentials are encrypted at rest and never shown again after saving.")}
        </p>
      </div>

      <Field
        label="Name"
        htmlFor="connector-name"
        required
        hint={
          existing
            ? undefined
            : "Lowercase letters, digits and dashes. Workflows refer to the connector by this name."
        }
      >
        {text("name", "connector-name", { disabled: existing != null, placeholder: "erp-webhook" })}
      </Field>

      <Field label="Kind">
        <Segmented<ConnectorKind>
          value={draft.kind}
          onChange={(k) => {
            if (!existing) set("kind", k);
          }}
          options={(Object.keys(KIND_LABEL) as ConnectorKind[]).map((k) => ({
            value: k,
            label: KIND_LABEL[k],
            icon: KIND_ICON[k],
          }))}
        />
      </Field>

      <Field label="Description" htmlFor="connector-description">
        {text("description", "connector-description")}
      </Field>

      {draft.kind === "webhook" && (
        <>
          <Field label="URL" htmlFor="connector-url" required>
            {text("url", "connector-url", { placeholder: "https://erp.example.com/hooks/documents" })}
          </Field>
          <Field
            label="Headers"
            htmlFor="connector-headers"
            hint="One per line, as Name: value. Credentials go in the Authorization header field below."
          >
            <TextArea
              id="connector-headers"
              rows={3}
              value={draft.headers}
              placeholder="X-Tenant: acme"
              onChange={(e) => set("headers", e.target.value)}
            />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field
              label="Max attempts"
              htmlFor="connector-attempts"
              hint="Retries 5xx, 429 and network errors with exponential backoff."
            >
              {text("max_attempts", "connector-attempts", { type: "number", min: 1, max: 5 })}
            </Field>
            <Field label="Timeout (seconds)" htmlFor="connector-timeout">
              {text("timeout_seconds", "connector-timeout", { type: "number", min: 1, max: 30 })}
            </Field>
          </div>
        </>
      )}

      {draft.kind === "s3" && (
        <>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Bucket" htmlFor="connector-bucket" required>
              {text("bucket", "connector-bucket", { placeholder: "docie-results" })}
            </Field>
            <Field label="Format" htmlFor="connector-s3-format">
              <Select
                id="connector-s3-format"
                value={draft.s3_format}
                onChange={(e) => set("s3_format", e.target.value)}
              >
                <option value="json">JSON</option>
                <option value="jsonl">JSON Lines</option>
                <option value="csv">CSV</option>
              </Select>
            </Field>
          </div>
          <Field
            label="Endpoint URL"
            htmlFor="connector-endpoint"
            hint="RustFS or any S3-compatible store. Leave blank for AWS."
          >
            {text("endpoint_url", "connector-endpoint", { placeholder: "http://rustfs:9000" })}
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Region" htmlFor="connector-region">
              {text("region", "connector-region", { placeholder: "us-east-1" })}
            </Field>
            <Field label="Access key ID" htmlFor="connector-access-key" required>
              {text("access_key_id", "connector-access-key")}
            </Field>
          </div>
          <Field label="Key prefix" htmlFor="connector-prefix" hint={varsHint}>
            {text("prefix", "connector-prefix", { className: "font-mono" })}
          </Field>
        </>
      )}

      {draft.kind === "email" && (
        <>
          <div className="grid grid-cols-3 gap-3">
            <Field label="SMTP host" htmlFor="connector-host" required className="col-span-2">
              {text("host", "connector-host", { placeholder: "smtp.example.com" })}
            </Field>
            <Field label="Port" htmlFor="connector-port">
              {text("port", "connector-port", { type: "number" })}
            </Field>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Connection security" htmlFor="connector-security">
              <Select
                id="connector-security"
                value={draft.security}
                onChange={(e) => set("security", e.target.value)}
              >
                <option value="starttls">STARTTLS</option>
                <option value="ssl">SSL/TLS</option>
                <option value="none">None</option>
              </Select>
            </Field>
            <Field label="Username" htmlFor="connector-username">
              {text("username", "connector-username")}
            </Field>
          </div>
          <Field label="From address" htmlFor="connector-from" required>
            {text("from_address", "connector-from", { placeholder: "workflows@example.com" })}
          </Field>
          <Field label="Recipients" htmlFor="connector-to" required hint="Comma-separated addresses.">
            {text("to", "connector-to", { placeholder: "finance@example.com" })}
          </Field>
          <div className="grid grid-cols-3 gap-3">
            <Field label="Subject" htmlFor="connector-subject" className="col-span-2" hint={varsHint}>
              {text("subject", "connector-subject")}
            </Field>
            <Field label="Attachment" htmlFor="connector-email-format">
              <Select
                id="connector-email-format"
                value={draft.email_format}
                onChange={(e) => set("email_format", e.target.value)}
              >
                <option value="csv">CSV</option>
                <option value="json">JSON</option>
              </Select>
            </Field>
          </div>
        </>
      )}

      <Field
        label={SECRET_LABEL[draft.kind]}
        htmlFor="connector-secret"
        hint={
          draft.kind === "webhook"
            ? "Each request carries X-ADBI-Signature: sha256 HMAC of \"<X-ADBI-Timestamp>.<body>\"."
            : undefined
        }
      >
        {text("secret", "connector-secret", {
          type: "password",
          autoComplete: "new-password",
          disabled: encryptionOff,
          placeholder: secretStored ? "Stored — leave blank to keep" : undefined,
        })}
      </Field>
      {secretStored && (
        <Checkbox
          label="Remove the stored secret"
          checked={draft.clear_secret}
          onChange={(e) => set("clear_secret", e.target.checked)}
        />
      )}
      {draft.kind === "webhook" && (
        <>
          <Field
            label="Authorization header"
            htmlFor="connector-authorization"
            hint="Sent as the Authorization header, encrypted at rest."
          >
            {text("authorization", "connector-authorization", {
              type: "password",
              autoComplete: "new-password",
              disabled: encryptionOff,
              placeholder: authStored ? "Stored — leave blank to keep" : "Bearer …",
            })}
          </Field>
          {authStored && (
            <Checkbox
              label="Remove the stored Authorization header"
              checked={draft.clear_authorization}
              onChange={(e) => set("clear_authorization", e.target.checked)}
            />
          )}
        </>
      )}

      {error && <Alert>{error}</Alert>}

      <div className="flex justify-end gap-2 border-t border-border pt-4">
        <Button type="button" variant="secondary" onClick={onCancel}>
          Cancel
        </Button>
        <Button type="submit" loading={saving}>
          {existing ? "Save" : "Create connector"}
        </Button>
      </div>
    </form>
  );
}
