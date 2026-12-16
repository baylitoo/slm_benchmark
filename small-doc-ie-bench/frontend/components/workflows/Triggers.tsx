"use client";
// Triggers: start workflow runs from a signed webhook, a watched bucket, a
// watched server folder or an IMAP mailbox. The signing secret is shown once
// (create / rotate); bucket keys and mailbox passwords are write-only.

import { useCallback, useMemo, useState } from "react";
import {
  Copy,
  Database,
  FlaskConical,
  FolderOpen,
  Mail,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Search,
  Terminal,
  Trash2,
  Webhook,
  Zap,
} from "lucide-react";

import {
  createTrigger,
  deleteTrigger,
  listTriggers,
  rotateTriggerSecret,
  testTrigger,
  testTriggerConnection,
  updateTrigger,
  type GraphMailConfig,
  type HookAuth,
  type ImapWatchConfig,
  type TriggerCreate,
  type TriggerKind,
  type TriggerList,
  type TriggerTestResult,
  type TriggerView,
} from "@/lib/api/workflow_triggers";
import { API_BASE } from "@/lib/env";
import { useI18n } from "@/lib/i18n";
import { usePolling } from "@/lib/usePolling";
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  Field,
  Segmented,
  Select,
  TextArea,
  TextInput,
} from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { WorkflowPreviewButton, WorkflowPreviewDisclosure } from "./WorkflowTargetPreview";
import { ResultLine } from "../patterns/ResultLine";
import { Table, type Column } from "../patterns/Table";
import { Toolbar } from "../patterns/Toolbar";

const POLL_MS = 15_000;
const WORKFLOW_RE = /^[a-z][a-z0-9-]{0,62}$/;
const KIND_LABEL: Record<TriggerKind, string> = {
  webhook: "Webhook",
  s3_watch: "Bucket",
  folder_watch: "Folder",
  email_imap: "Email",
  email_graph: "Microsoft 365",
};
const KIND_ICON: Record<TriggerKind, typeof Webhook> = {
  webhook: Webhook,
  s3_watch: Database,
  folder_watch: FolderOpen,
  email_imap: Mail,
  email_graph: Mail,
};
const KINDS: TriggerKind[] = ["webhook", "s3_watch", "folder_watch", "email_imap", "email_graph"];

function relative(iso: string | null, t: (s: string) => string): string {
  if (!iso) return t("never");
  const seconds = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (seconds < 90) return t("just now");
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  if (seconds < 86_400) return `${Math.round(seconds / 3600)}h`;
  return `${Math.round(seconds / 86_400)}d`;
}

export function sourceLabel(trigger: TriggerView): string {
  const config = trigger.config as Record<string, string | undefined>;
  if (trigger.kind === "webhook") return trigger.hook_path ?? "";
  if (trigger.kind === "s3_watch") return `s3://${config.bucket ?? ""}/${config.prefix ?? ""}`;
  if (trigger.kind === "email_imap")
    return `${config.username ?? ""} · ${config.host ?? ""}/${config.folder ?? "INBOX"}`;
  if (trigger.kind === "email_graph")
    return `${config.mailbox ?? ""} · Microsoft 365/${config.folder ?? "inbox"}`;
  const pattern = config.pattern && config.pattern !== "*" ? `/${config.pattern}` : "";
  return `${config.path ?? ""}${pattern}`;
}

/** Copy-paste curl commands for a webhook trigger. `secret` defaults to an env var. */
export function curlExamples(
  trigger: TriggerView,
  apiBase: string,
  secret?: string | null,
): { title: string; code: string }[] {
  const url = `${apiBase}${trigger.hook_path ?? ""}`;
  if (trigger.auth === "api_key") {
    return [
      {
        title: "Upload a file",
        code: [
          `curl -X POST "${url}" \\`,
          `  -H "X-API-Key: $ADBI_API_KEY" \\`,
          `  -F file=@invoice.pdf -F customer=acme`,
        ].join("\n"),
      },
      {
        title: "Send JSON input",
        code: [
          `curl -X POST "${url}" \\`,
          `  -H "X-API-Key: $ADBI_API_KEY" -H "Content-Type: application/json" \\`,
          `  --data-binary '{"invoice_id":"INV-7"}'`,
        ].join("\n"),
      },
    ];
  }
  const head = [`URL="${url}"`, `SECRET="${secret ?? "$ADBI_TRIGGER_SECRET"}"`, `TS=$(date +%s)`];
  return [
    {
      title: "Send JSON input",
      code: [
        ...head,
        `BODY='{"invoice_id":"INV-7"}'`,
        `SIG=$(printf '%s.%s' "$TS" "$BODY" | openssl dgst -sha256 -hmac "$SECRET" | sed 's/^.* //')`,
        `curl -X POST "$URL" -H "Content-Type: application/json" \\`,
        `  -H "X-ADBI-Timestamp: $TS" -H "X-ADBI-Signature: sha256=$SIG" \\`,
        `  --data-binary "$BODY"`,
      ].join("\n"),
    },
    {
      title: "Upload a file",
      code: [
        ...head,
        `FILE=invoice.pdf`,
        `SIG=$({ printf '%s.' "$TS"; cat "$FILE"; } | openssl dgst -sha256 -hmac "$SECRET" | sed 's/^.* //')`,
        `curl -X POST "$URL" -H "Content-Type: application/pdf" -H "X-ADBI-Filename: $FILE" \\`,
        `  -H "X-ADBI-Timestamp: $TS" -H "X-ADBI-Signature: sha256=$SIG" \\`,
        `  --data-binary @"$FILE"`,
      ].join("\n"),
    },
  ];
}

function CodeBlock({ code }: { code: string }) {
  const { t } = useI18n();
  return (
    <div className="relative">
      <pre className="scroll-thin overflow-x-auto rounded-md border border-border bg-muted/40 p-3 pr-10 font-mono text-[11px] leading-relaxed text-foreground">
        {code}
      </pre>
      <button
        type="button"
        onClick={() => void navigator.clipboard?.writeText(code)}
        aria-label={t("Copy")}
        className="absolute right-2 top-2 grid h-7 w-7 place-items-center rounded-md text-muted-foreground transition hover:bg-muted hover:text-foreground"
      >
        <Copy className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

function CurlPanel({ trigger, secret }: { trigger: TriggerView; secret?: string | null }) {
  const { t } = useI18n();
  return (
    <div className="space-y-3">
      {curlExamples(trigger, API_BASE, secret).map((example) => (
        <div key={example.title}>
          <p className="mb-1 text-xs font-medium text-foreground">{t(example.title)}</p>
          <CodeBlock code={example.code} />
        </div>
      ))}
      {trigger.auth === "hmac" && (
        <p className="text-[11px] text-muted-foreground">
          {t(
            "The signature is HMAC-SHA256 of the timestamp, a dot, then the raw body. Requests older than 5 minutes are refused, and a replayed request starts no second run.",
          )}
        </p>
      )}
    </div>
  );
}

export interface Draft {
  name: string;
  workflow: string;
  kind: TriggerKind;
  auth: HookAuth;
  input: string;
  endpoint: string;
  bucket: string;
  prefix: string;
  region: string;
  accessKey: string;
  secretKey: string;
  suffixes: string;
  path: string;
  pattern: string;
  recursive: boolean;
  fireExisting: boolean;
  imapHost: string;
  imapPort: string;
  imapSecurity: "tls" | "starttls";
  imapUser: string;
  imapPassword: string;
  imapFolder: string;
  fromPattern: string;
  subjectPattern: string;
  attachmentTypes: string;
  maxSizeMb: string;
  postAction: "none" | "mark_seen" | "move";
  moveTo: string;
  graphTenant: string;
  graphClientId: string;
  graphSecret: string;
  graphMailbox: string;
  graphFolder: string;
}

export const EMPTY_DRAFT: Draft = {
  name: "",
  workflow: "",
  kind: "webhook",
  auth: "hmac",
  input: "{}",
  endpoint: "",
  bucket: "",
  prefix: "",
  region: "us-east-1",
  accessKey: "",
  secretKey: "",
  suffixes: ".pdf",
  path: "",
  pattern: "*",
  recursive: false,
  fireExisting: false,
  imapHost: "",
  imapPort: "993",
  imapSecurity: "tls",
  imapUser: "",
  imapPassword: "",
  imapFolder: "INBOX",
  fromPattern: "",
  subjectPattern: "",
  attachmentTypes: ".pdf",
  maxSizeMb: "25",
  postAction: "mark_seen",
  moveTo: "",
  graphTenant: "",
  graphClientId: "",
  graphSecret: "",
  graphMailbox: "",
  graphFolder: "inbox",
};

const splitList = (value: string) =>
  value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

/** Draft -> mailbox config, or an error message. */
export function imapConfig(draft: Draft): ImapWatchConfig | string {
  if (!draft.imapHost.trim()) return "Host is required.";
  if (!draft.imapUser.trim()) return "Username is required.";
  const port = Number(draft.imapPort);
  if (!Number.isInteger(port) || port < 1 || port > 65535)
    return "Port must be a number between 1 and 65535.";
  const maxSize = Number(draft.maxSizeMb);
  if (!Number.isInteger(maxSize) || maxSize < 1 || maxSize > 50)
    return "Max size must be between 1 and 50 MB.";
  if (draft.postAction === "move" && !draft.moveTo.trim())
    return "Choose the folder to move messages to.";
  return {
    host: draft.imapHost.trim(),
    port,
    security: draft.imapSecurity,
    username: draft.imapUser.trim(),
    folder: draft.imapFolder.trim() || "INBOX",
    from_pattern: draft.fromPattern.trim(),
    subject_pattern: draft.subjectPattern.trim(),
    extensions: splitList(draft.attachmentTypes),
    max_size_mb: maxSize,
    post_action: draft.postAction,
    move_to: draft.postAction === "move" ? draft.moveTo.trim() : "",
    fire_existing: draft.fireExisting,
  };
}

/** Draft -> Microsoft 365 mailbox config, or an error message. */
export function graphConfig(draft: Draft): GraphMailConfig | string {
  if (!draft.graphTenant.trim()) return "Tenant is required.";
  if (!draft.graphClientId.trim()) return "Application (client) ID is required.";
  if (!draft.graphMailbox.trim()) return "Mailbox is required.";
  const maxSize = Number(draft.maxSizeMb);
  if (!Number.isInteger(maxSize) || maxSize < 1 || maxSize > 50)
    return "Max size must be between 1 and 50 MB.";
  if (draft.postAction === "move" && !draft.moveTo.trim())
    return "Choose the folder to move messages to.";
  return {
    tenant: draft.graphTenant.trim(),
    client_id: draft.graphClientId.trim(),
    mailbox: draft.graphMailbox.trim(),
    folder: draft.graphFolder.trim() || "inbox",
    from_pattern: draft.fromPattern.trim(),
    subject_pattern: draft.subjectPattern.trim(),
    extensions: splitList(draft.attachmentTypes),
    max_size_mb: maxSize,
    post_action: draft.postAction === "mark_seen" ? "mark_read" : draft.postAction,
    move_to: draft.postAction === "move" ? draft.moveTo.trim() : "",
    fire_existing: draft.fireExisting,
  };
}

/** Draft -> create payload, or an error message. */
export function toPayload(draft: Draft): TriggerCreate | string {
  if (!draft.name.trim()) return "Name is required.";
  if (!WORKFLOW_RE.test(draft.workflow.trim()))
    return "Workflow must be lowercase letters, digits and dashes.";
  let input: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(draft.input.trim() || "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
    input = parsed as Record<string, unknown>;
  } catch {
    return "Static input must be a JSON object.";
  }
  const base = { name: draft.name.trim(), workflow: draft.workflow.trim(), kind: draft.kind, input };
  if (draft.kind === "webhook") return { ...base, auth: draft.auth };
  if (draft.kind === "s3_watch") {
    if (!draft.bucket.trim()) return "Bucket is required.";
    return {
      ...base,
      config: {
        endpoint_url: draft.endpoint.trim() || null,
        bucket: draft.bucket.trim(),
        prefix: draft.prefix.trim(),
        region: draft.region.trim() || "us-east-1",
        access_key_id: draft.accessKey.trim(),
        suffixes: splitList(draft.suffixes),
        fire_existing: draft.fireExisting,
      },
      ...(draft.secretKey ? { secret_access_key: draft.secretKey } : {}),
    };
  }
  if (draft.kind === "email_imap") {
    const config = imapConfig(draft);
    if (typeof config === "string") return config;
    if (!draft.imapPassword) return "Password is required.";
    return { ...base, config, password: draft.imapPassword };
  }
  if (draft.kind === "email_graph") {
    const config = graphConfig(draft);
    if (typeof config === "string") return config;
    if (!draft.graphSecret) return "Client secret is required.";
    return { ...base, config, client_secret: draft.graphSecret };
  }
  if (!draft.path.trim()) return "Folder is required.";
  return {
    ...base,
    config: {
      path: draft.path.trim(),
      pattern: draft.pattern.trim() || "*",
      recursive: draft.recursive,
      fire_existing: draft.fireExisting,
    },
  };
}

function CreateDialog({
  open,
  onClose,
  onCreated,
  list,
}: {
  open: boolean;
  onClose: () => void;
  onCreated: (result: { trigger: TriggerView; secret: string | null }) => void;
  list: TriggerList | null;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Draft>(EMPTY_DRAFT);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [probe, setProbe] = useState<TriggerTestResult | null>(null);
  const [probing, setProbing] = useState(false);
  const set = <K extends keyof Draft>(key: K, value: Draft[K]) =>
    setDraft((d) => ({ ...d, [key]: value }));
  const roots = list?.watch_roots ?? [];

  async function checkConnection() {
    const graph = draft.kind === "email_graph";
    const config = graph ? graphConfig(draft) : imapConfig(draft);
    const credential = graph ? draft.graphSecret : draft.imapPassword;
    if (typeof config === "string" || !credential) {
      const missing = graph ? "Client secret is required." : "Password is required.";
      setError(typeof config === "string" ? config : missing);
      return;
    }
    setProbing(true);
    setError(null);
    setProbe(null);
    try {
      setProbe(
        await testTriggerConnection(
          graph
            ? { kind: "email_graph", config: config as GraphMailConfig, client_secret: credential }
            : { config: config as ImapWatchConfig, password: credential },
        ),
      );
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setProbing(false);
    }
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const payload = toPayload(draft);
    if (typeof payload === "string") {
      setError(payload);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      onCreated(await createTrigger(payload));
      setDraft(EMPTY_DRAFT);
      setProbe(null);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="New trigger"
      subtitle="Each event starts one run of the workflow."
      className="max-w-xl"
    >
      <form onSubmit={submit} className="space-y-3">
        <Segmented
          value={draft.kind}
          onChange={(kind) => set("kind", kind)}
          options={KINDS.map((value) => ({
            value,
            label: KIND_LABEL[value],
            icon: KIND_ICON[value],
          }))}
        />
        <div className="grid grid-cols-2 gap-3">
          <Field label="Name" htmlFor="trigger-name">
            <TextInput
              id="trigger-name"
              value={draft.name}
              onChange={(e) => set("name", e.target.value)}
              placeholder="Invoice inbox"
              autoFocus
            />
          </Field>
          <Field label="Workflow" htmlFor="trigger-workflow">
            <TextInput
              id="trigger-workflow"
              value={draft.workflow}
              onChange={(e) => set("workflow", e.target.value)}
              placeholder="invoice-intake"
            />
            <WorkflowPreviewDisclosure name={draft.workflow} />
          </Field>
        </div>

        {draft.kind === "webhook" && (
          <Field
            label="Authentication"
            htmlFor="trigger-auth"
            hint={
              draft.auth === "hmac"
                ? "Callers sign each request with a secret shown once after creation."
                : "Callers send an API key of this tenant in X-API-Key."
            }
          >
            <Select
              id="trigger-auth"
              value={draft.auth}
              onChange={(e) => set("auth", e.target.value as HookAuth)}
            >
              <option value="hmac">HMAC signature</option>
              <option value="api_key">API key</option>
            </Select>
          </Field>
        )}

        {draft.kind === "s3_watch" && (
          <>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Endpoint" htmlFor="trigger-endpoint" hint="Empty for AWS S3.">
                <TextInput
                  id="trigger-endpoint"
                  value={draft.endpoint}
                  onChange={(e) => set("endpoint", e.target.value)}
                  placeholder="http://rustfs:9000"
                />
              </Field>
              <Field label="Region" htmlFor="trigger-region">
                <TextInput
                  id="trigger-region"
                  value={draft.region}
                  onChange={(e) => set("region", e.target.value)}
                />
              </Field>
              <Field label="Bucket" htmlFor="trigger-bucket">
                <TextInput
                  id="trigger-bucket"
                  value={draft.bucket}
                  onChange={(e) => set("bucket", e.target.value)}
                  placeholder="invoices"
                />
              </Field>
              <Field label="Prefix" htmlFor="trigger-prefix">
                <TextInput
                  id="trigger-prefix"
                  value={draft.prefix}
                  onChange={(e) => set("prefix", e.target.value)}
                  placeholder="incoming/"
                />
              </Field>
              <Field label="Access key ID" htmlFor="trigger-access">
                <TextInput
                  id="trigger-access"
                  value={draft.accessKey}
                  onChange={(e) => set("accessKey", e.target.value)}
                  autoComplete="off"
                />
              </Field>
              <Field label="Secret access key" htmlFor="trigger-secret" hint="Stored encrypted.">
                <TextInput
                  id="trigger-secret"
                  type="password"
                  value={draft.secretKey}
                  onChange={(e) => set("secretKey", e.target.value)}
                  autoComplete="new-password"
                />
              </Field>
            </div>
            <Field
              label="File types"
              htmlFor="trigger-suffixes"
              hint="Comma-separated; empty = every object."
            >
              <TextInput
                id="trigger-suffixes"
                value={draft.suffixes}
                onChange={(e) => set("suffixes", e.target.value)}
              />
            </Field>
          </>
        )}

        {draft.kind === "folder_watch" && (
          <>
            {roots.length === 0 ? (
              <Alert tone="warn">
                {t(
                  "Folder watching is off. Set DOCIE_WORKFLOW_WATCH_ROOTS on the server to the folders it may read.",
                )}
              </Alert>
            ) : (
              <p className="text-xs text-muted-foreground">
                {t("Allowed roots")}: <code className="font-mono">{roots.join(", ")}</code>
              </p>
            )}
            <div className="grid grid-cols-2 gap-3">
              <Field label="Folder" htmlFor="trigger-path">
                <TextInput
                  id="trigger-path"
                  value={draft.path}
                  onChange={(e) => set("path", e.target.value)}
                  placeholder={roots[0] ? `${roots[0]}/scans` : "/data/inbox"}
                />
              </Field>
              <Field label="Pattern" htmlFor="trigger-pattern">
                <TextInput
                  id="trigger-pattern"
                  value={draft.pattern}
                  onChange={(e) => set("pattern", e.target.value)}
                  placeholder="*.pdf"
                />
              </Field>
            </div>
            <Checkbox
              label="Include subfolders"
              checked={draft.recursive}
              onChange={(e) => set("recursive", e.target.checked)}
            />
          </>
        )}

        {draft.kind === "email_imap" && (
          <>
            <div className="grid grid-cols-3 gap-3">
              <Field label="IMAP host" htmlFor="trigger-imap-host">
                <TextInput
                  id="trigger-imap-host"
                  value={draft.imapHost}
                  onChange={(e) => set("imapHost", e.target.value)}
                  placeholder="imap.example.com"
                />
              </Field>
              <Field label="Security" htmlFor="trigger-imap-security">
                <Select
                  id="trigger-imap-security"
                  value={draft.imapSecurity}
                  onChange={(e) => {
                    const security = e.target.value as Draft["imapSecurity"];
                    setDraft((d) => ({
                      ...d,
                      imapSecurity: security,
                      imapPort:
                        d.imapPort === "993" || d.imapPort === "143"
                          ? security === "tls"
                            ? "993"
                            : "143"
                          : d.imapPort,
                    }));
                  }}
                >
                  <option value="tls">TLS</option>
                  <option value="starttls">STARTTLS</option>
                </Select>
              </Field>
              <Field label="Port" htmlFor="trigger-imap-port">
                <TextInput
                  id="trigger-imap-port"
                  inputMode="numeric"
                  value={draft.imapPort}
                  onChange={(e) => set("imapPort", e.target.value)}
                />
              </Field>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Username" htmlFor="trigger-imap-user">
                <TextInput
                  id="trigger-imap-user"
                  value={draft.imapUser}
                  onChange={(e) => set("imapUser", e.target.value)}
                  placeholder="invoices@example.com"
                  autoComplete="off"
                />
              </Field>
              <Field label="Password" htmlFor="trigger-imap-password" hint="Stored encrypted.">
                <TextInput
                  id="trigger-imap-password"
                  type="password"
                  value={draft.imapPassword}
                  onChange={(e) => set("imapPassword", e.target.value)}
                  autoComplete="new-password"
                />
              </Field>
              <Field label="Folder" htmlFor="trigger-imap-folder">
                <TextInput
                  id="trigger-imap-folder"
                  value={draft.imapFolder}
                  onChange={(e) => set("imapFolder", e.target.value)}
                />
              </Field>
            </div>
          </>
        )}

        {draft.kind === "email_graph" && (
          <>
            <p className="text-[11px] text-muted-foreground">
              {t(
                "Uses a Microsoft Entra app registration with the Mail.Read application permission (Mail.ReadWrite to mark as read or move).",
              )}
            </p>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Tenant" htmlFor="trigger-graph-tenant" hint="Directory ID or domain.">
                <TextInput
                  id="trigger-graph-tenant"
                  value={draft.graphTenant}
                  onChange={(e) => set("graphTenant", e.target.value)}
                  placeholder="contoso.onmicrosoft.com"
                />
              </Field>
              <Field label="Application (client) ID" htmlFor="trigger-graph-client">
                <TextInput
                  id="trigger-graph-client"
                  value={draft.graphClientId}
                  onChange={(e) => set("graphClientId", e.target.value)}
                  autoComplete="off"
                />
              </Field>
              <Field label="Client secret" htmlFor="trigger-graph-secret" hint="Stored encrypted.">
                <TextInput
                  id="trigger-graph-secret"
                  type="password"
                  value={draft.graphSecret}
                  onChange={(e) => set("graphSecret", e.target.value)}
                  autoComplete="new-password"
                />
              </Field>
              <Field label="Mailbox" htmlFor="trigger-graph-mailbox">
                <TextInput
                  id="trigger-graph-mailbox"
                  value={draft.graphMailbox}
                  onChange={(e) => set("graphMailbox", e.target.value)}
                  placeholder="invoices@example.com"
                  autoComplete="off"
                />
              </Field>
              <Field
                label="Folder"
                htmlFor="trigger-graph-folder"
                hint="inbox, archive, or a folder ID."
              >
                <TextInput
                  id="trigger-graph-folder"
                  value={draft.graphFolder}
                  onChange={(e) => set("graphFolder", e.target.value)}
                />
              </Field>
            </div>
          </>
        )}

        {(draft.kind === "email_imap" || draft.kind === "email_graph") && (
          <>
            <div className="grid grid-cols-2 gap-3">
              <Field
                label="Attachment types"
                htmlFor="trigger-imap-types"
                hint="Comma-separated; empty = every message."
              >
                <TextInput
                  id="trigger-imap-types"
                  value={draft.attachmentTypes}
                  onChange={(e) => set("attachmentTypes", e.target.value)}
                />
              </Field>
              <Field label="From (regex)" htmlFor="trigger-imap-from">
                <TextInput
                  id="trigger-imap-from"
                  value={draft.fromPattern}
                  onChange={(e) => set("fromPattern", e.target.value)}
                  placeholder="@supplier\.com$"
                />
              </Field>
              <Field label="Subject (regex)" htmlFor="trigger-imap-subject">
                <TextInput
                  id="trigger-imap-subject"
                  value={draft.subjectPattern}
                  onChange={(e) => set("subjectPattern", e.target.value)}
                  placeholder="invoice|facture"
                />
              </Field>
              <Field label="Max size (MB)" htmlFor="trigger-imap-size">
                <TextInput
                  id="trigger-imap-size"
                  inputMode="numeric"
                  value={draft.maxSizeMb}
                  onChange={(e) => set("maxSizeMb", e.target.value)}
                />
              </Field>
              <Field label="After the run starts" htmlFor="trigger-imap-after">
                <Select
                  id="trigger-imap-after"
                  value={draft.postAction}
                  onChange={(e) => set("postAction", e.target.value as Draft["postAction"])}
                >
                  <option value="mark_seen">{t("Mark as read")}</option>
                  <option value="move">{t("Move to folder")}</option>
                  <option value="none">{t("Leave unchanged")}</option>
                </Select>
              </Field>
            </div>
            {draft.postAction === "move" && (
              <Field label="Move to" htmlFor="trigger-imap-move">
                <TextInput
                  id="trigger-imap-move"
                  value={draft.moveTo}
                  onChange={(e) => set("moveTo", e.target.value)}
                  placeholder="Processed"
                />
              </Field>
            )}
            <div className="flex items-center gap-3">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                loading={probing}
                onClick={checkConnection}
              >
                Test connection
              </Button>
              <span className="text-[11px] text-muted-foreground">
                {t("Signs in and counts messages; nothing is changed.")}
              </span>
            </div>
            {probe && <Alert tone={probe.ok ? "info" : "err"}>{probe.detail}</Alert>}
          </>
        )}

        {draft.kind !== "webhook" && (
          <Checkbox
            label={
              draft.kind === "email_imap" || draft.kind === "email_graph"
                ? "Also start runs for messages already there"
                : "Also start runs for files already there"
            }
            hint="Off: the first poll only records what exists; new arrivals start runs."
            checked={draft.fireExisting}
            onChange={(e) => set("fireExisting", e.target.checked)}
          />
        )}

        <Field
          label="Static input"
          htmlFor="trigger-input"
          hint="JSON merged into every run's input."
        >
          <TextArea
            id="trigger-input"
            rows={3}
            value={draft.input}
            onChange={(e) => set("input", e.target.value)}
            className="font-mono text-xs"
          />
        </Field>

        {error && <Alert tone="err">{t(error)}</Alert>}
        <div className="flex justify-end gap-2 pt-1">
          <Button type="button" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" loading={busy}>
            Create trigger
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function TestDialog({
  result,
  onClose,
}: {
  result: { trigger: TriggerView; outcome: TriggerTestResult } | null;
  onClose: () => void;
}) {
  const { t } = useI18n();
  if (!result) return null;
  const { trigger, outcome } = result;
  return (
    <Dialog open onClose={onClose} title="Test result" subtitle={trigger.name} className="max-w-xl">
      <div className="space-y-3">
        <Alert tone={outcome.ok ? "info" : "err"}>{outcome.detail}</Alert>
        {trigger.kind !== "webhook" && outcome.ok && (
          <p className="text-[11px] text-muted-foreground">
            {t(
              "Listed from the API server. Polls run on the worker, which must see the same source.",
            )}
          </p>
        )}
        {outcome.sample.length > 0 && (
          <ul className="divide-y divide-border rounded-md border border-border text-xs">
            {outcome.sample.map((item) => (
              <li key={item.key} className="flex items-center justify-between gap-2 px-3 py-1.5">
                <code className="min-w-0 truncate font-mono">{item.key}</code>
                {item.new && <Badge tone="info">{t("new")}</Badge>}
              </li>
            ))}
          </ul>
        )}
      </div>
    </Dialog>
  );
}

export function Triggers({ active }: { active: boolean }) {
  const { t } = useI18n();
  const fetchList = useCallback(() => listTriggers(), []);
  const state = usePolling<TriggerList>(fetchList, POLL_MS, active);
  const { refresh } = state;
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [revealed, setRevealed] = useState<{ trigger: TriggerView; secret: string } | null>(null);
  const [curlFor, setCurlFor] = useState<TriggerView | null>(null);
  const [tested, setTested] = useState<{
    trigger: TriggerView;
    outcome: TriggerTestResult;
  } | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [kind, setKind] = useState<"all" | TriggerKind>("all");

  const rows = useMemo(() => state.data?.triggers ?? [], [state.data]);
  const shown = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    return rows.filter(
      (row) =>
        (kind === "all" || row.kind === kind) &&
        (!needle ||
          row.name.toLowerCase().includes(needle) ||
          row.workflow.toLowerCase().includes(needle) ||
          sourceLabel(row).toLowerCase().includes(needle)),
    );
  }, [rows, filter, kind]);

  async function act(row: TriggerView, action: () => Promise<void>) {
    setBusyId(row.id);
    setError(null);
    try {
      await action();
      refresh();
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setBusyId(null);
    }
  }

  function rotate(row: TriggerView) {
    if (!window.confirm(t("Rotate the secret? Callers using the old one are refused immediately.")))
      return;
    void act(row, async () => {
      const result = await rotateTriggerSecret(row.id);
      if (result.secret) setRevealed({ trigger: result.trigger, secret: result.secret });
    });
  }

  function remove(row: TriggerView) {
    if (!window.confirm(`${t("Delete trigger")} "${row.name}"?`)) return;
    void act(row, async () => {
      await deleteTrigger(row.id);
    });
  }

  const columns: Column<TriggerView>[] = [
    {
      key: "name",
      header: "Trigger",
      sortAccessor: (row) => row.name,
      render: (row) => {
        const Icon = KIND_ICON[row.kind];
        return (
          <div className="flex min-w-0 items-center gap-2">
            <Icon className="h-4 w-4 shrink-0 text-muted-foreground" />
            <div className="min-w-0">
              <div className="truncate font-medium text-foreground">{row.name}</div>
              <code className="font-mono text-[11px] text-muted-foreground">{row.id}</code>
            </div>
          </div>
        );
      },
    },
    {
      key: "workflow",
      header: "Workflow",
      sortAccessor: (row) => row.workflow,
      render: (row) => <WorkflowPreviewButton name={row.workflow} />,
    },
    {
      key: "source",
      header: "Source",
      render: (row) => (
        <div className="min-w-0">
          <code className="block max-w-[18rem] truncate font-mono text-xs text-muted-foreground">
            {sourceLabel(row)}
          </code>
          {row.kind === "webhook" && (
            <span className="text-[11px] text-muted-foreground">
              {row.auth === "hmac" ? t("HMAC signature") : t("API key")}
            </span>
          )}
        </div>
      ),
    },
    {
      key: "status",
      header: "Status",
      sortAccessor: (row) => (row.enabled ? (row.last_error ? 1 : 0) : 2),
      render: (row) =>
        !row.enabled ? (
          <Badge tone="neutral">{t("paused")}</Badge>
        ) : row.last_error ? (
          <span title={row.last_error}>
            <Badge tone="warn">{t("error")}</Badge>
          </span>
        ) : (
          <Badge tone="ok">{t("active")}</Badge>
        ),
    },
    {
      key: "fired",
      header: "Last run",
      sortAccessor: (row) => row.last_fired_at ?? "",
      render: (row) => (
        <span className="text-muted-foreground">
          {relative(row.last_fired_at, t)}
          <span className="ml-1 tabular-nums">· {row.fire_count}</span>
        </span>
      ),
    },
    {
      key: "actions",
      header: "",
      className: "text-right",
      render: (row) => (
        <div className="flex justify-end gap-1">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            title={row.kind === "webhook" ? "Start a test run" : "List the source (dry run)"}
            aria-label={`${t("Test")} ${row.name}`}
            disabled={busyId === row.id}
            onClick={() =>
              void act(row, async () => {
                setTested({ trigger: row, outcome: await testTrigger(row.id) });
              })
            }
          >
            <FlaskConical className="h-3.5 w-3.5" />
          </Button>
          {row.kind === "webhook" && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              title="curl example"
              aria-label={`curl ${row.name}`}
              onClick={() => setCurlFor(row)}
            >
              <Terminal className="h-3.5 w-3.5" />
            </Button>
          )}
          {row.kind === "webhook" && row.auth === "hmac" && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              title="Rotate the signing secret"
              aria-label={`${t("Rotate secret")} ${row.name}`}
              disabled={busyId === row.id}
              onClick={() => rotate(row)}
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
          )}
          <Button
            type="button"
            variant="ghost"
            size="sm"
            title={row.enabled ? "Pause" : "Resume"}
            aria-label={`${row.enabled ? t("Pause") : t("Resume")} ${row.name}`}
            disabled={busyId === row.id}
            onClick={() =>
              void act(row, async () => {
                await updateTrigger(row.id, { enabled: !row.enabled });
              })
            }
          >
            {row.enabled ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            title="Delete"
            aria-label={`${t("Delete")} ${row.name}`}
            disabled={busyId === row.id}
            onClick={() => remove(row)}
          >
            <Trash2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="Triggers"
        subtitle="Start workflows from webhooks, mailboxes, watched folders and buckets."
        actions={
          <Button type="button" onClick={() => setCreating(true)}>
            <Plus className="h-4 w-4" /> New trigger
          </Button>
        }
      />

      <div className="space-y-4">
        {state.data && !state.data.encryption_configured && (
          <Alert tone="warn">
            {t(
              "API_KEY_ENCRYPTION_KEY is not set, so signed webhooks and bucket credentials cannot be stored.",
            )}
          </Alert>
        )}
        {error && <Alert tone="err">{error}</Alert>}

        {revealed && (
          <div className="space-y-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-5">
            <p className="text-sm font-medium text-amber-700 dark:text-amber-400">
              {t("Copy this signing secret now. It is not shown again.")}
            </p>
            <CodeBlock code={revealed.secret} />
            <CurlPanel trigger={revealed.trigger} secret={revealed.secret} />
            <div className="flex justify-end">
              <Button type="button" variant="secondary" size="sm" onClick={() => setRevealed(null)}>
                Done
              </Button>
            </div>
          </div>
        )}

        <Toolbar>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
            <TextInput
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter by name, workflow or source"
              aria-label="Filter triggers"
              className="w-72 pl-8"
            />
          </div>
          <Segmented
            value={kind}
            onChange={setKind}
            options={[
              { value: "all", label: "All" },
              { value: "webhook", label: "Webhooks" },
              { value: "s3_watch", label: "Buckets" },
              { value: "folder_watch", label: "Folders" },
              { value: "email_imap", label: "Mailboxes" },
              { value: "email_graph", label: "Microsoft 365" },
            ]}
          />
        </Toolbar>

        <div>
          <ResultLine
            shown={shown.length}
            total={rows.length}
            noun="triggers"
            onFetch={refresh}
            fetching={state.loading}
          />
          <Table
            columns={columns}
            rows={state.data ? shown : null}
            getRowKey={(row) => row.id}
            loading={state.loading}
            error={state.error}
            emptyLabel={rows.length ? "No triggers match this filter" : "No triggers yet"}
            emptyDescription={
              rows.length
                ? "Clear the filter to see every trigger."
                : "Create a webhook, or watch a mailbox, bucket or folder, to start runs without clicking Run."
            }
            emptyIcon={<Zap className="h-5 w-5" />}
          />
        </div>
      </div>

      <CreateDialog
        open={creating}
        onClose={() => setCreating(false)}
        list={state.data}
        onCreated={(result) => {
          setCreating(false);
          if (result.secret) setRevealed({ trigger: result.trigger, secret: result.secret });
          else if (result.trigger.kind === "webhook") setCurlFor(result.trigger);
          refresh();
        }}
      />
      <Dialog
        open={curlFor !== null}
        onClose={() => setCurlFor(null)}
        title="Call this webhook"
        subtitle={curlFor?.name}
        className="max-w-2xl"
      >
        {curlFor && <CurlPanel trigger={curlFor} />}
      </Dialog>
      <TestDialog result={tested} onClose={() => setTested(null)} />
    </div>
  );
}
