"use client";

import { useState } from "react";
import { Copy, Pencil, Plus, Send, ShieldCheck, Trash2 } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { Table, type Column } from "../patterns/Table";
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
  TextArea,
  TextInput,
} from "../ui";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { API_BASE } from "@/lib/env";
import { GatewayLatency, TimingBar } from "./GatewayLatency";
import { classifierDeployments, getGuardrailModels } from "@/lib/api/security_guardrails";
import {
  createUpstream,
  deleteUpstream,
  dryRunUpstream,
  gatewayChat,
  gatewayPath,
  listUpstreams,
  updateUpstream,
  type DryRun,
  type GatewayChatBody,
  type GatewayCompletion,
  type Upstream,
  type UpstreamInput,
  type UpstreamKind,
} from "@/lib/api/security_gateway";

const KINDS: { value: UpstreamKind; label: string }[] = [
  { value: "openai", label: "OpenAI" },
  { value: "anthropic", label: "Anthropic" },
  { value: "mistral", label: "Mistral" },
  { value: "openai_compatible", label: "OpenAI-compatible" },
];

const KIND_LABEL = Object.fromEntries(KINDS.map((k) => [k.value, k.label])) as Record<
  UpstreamKind,
  string
>;

const GUARD_CHECKS = ["prompt_injection", "jailbreak", "secrets"];

const SAMPLE =
  "Draft a polite reply to Jane Doe (jane.doe@acme.fr, 06 12 34 56 78) confirming the refund " +
  "to IBAN FR14 2004 1010 0505 0001 3M02 606.";

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function splitList(value: string): string[] {
  return value
    .split(/[\n,]/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function partText(part: unknown): string {
  return part && typeof part === "object" && "text" in part ? String(part.text) : "";
}

/** Text of the outbound messages, whatever the provider's wire format. */
export function sentText(dry: DryRun): string {
  const body = dry.request.body as {
    system?: string;
    messages?: { role: string; content: unknown }[];
  };
  const lines: string[] = [];
  if (body.system) lines.push(`system: ${body.system}`);
  for (const message of body.messages ?? []) {
    const content = message.content;
    const text =
      typeof content === "string"
        ? content
        : Array.isArray(content)
          ? content.map(partText).join("")
          : "";
    lines.push(`${message.role}: ${text}`);
  }
  return lines.join("\n\n");
}

export function sdkSnippet(upstream: string, model: string): string {
  return [
    "from openai import OpenAI",
    "",
    "client = OpenAI(",
    `    base_url="${API_BASE}${gatewayPath(upstream || "<upstream>")}",`,
    '    api_key="unused",  # the provider key stays on the gateway',
    '    default_headers={"X-API-Key": "<your ADBI API key>"},',
    ")",
    "reply = client.chat.completions.create(",
    `    model="${model || "<model>"}",`,
    '    messages=[{"role": "user", "content": "Email jane.doe@acme.fr about her refund."}],',
    '    extra_body={"adbi": {"entity_types": ["EMAIL", "PHONE", "IBAN"]}},',
    ")",
    "print(reply.choices[0].message.content)  # personal data restored",
  ].join("\n");
}

interface Draft {
  name: string;
  kind: UpstreamKind;
  base_url: string;
  api_key: string;
  default_model: string;
  allowed_models: string;
  drop_params: boolean | null;
}

const EMPTY_DRAFT: Draft = {
  name: "",
  kind: "openai",
  base_url: "",
  api_key: "",
  default_model: "",
  allowed_models: "",
  drop_params: null,
};

function draftFor(editing: Upstream | null): Draft {
  if (!editing) return EMPTY_DRAFT;
  return {
    name: editing.name,
    kind: editing.kind,
    base_url: editing.base_url,
    api_key: "",
    default_model: editing.default_model ?? "",
    allowed_models: editing.allowed_models.join(", "),
    drop_params: editing.drop_unsupported_params,
  };
}

function UpstreamDialog({
  editing,
  defaults,
  onClose,
  onSaved,
}: {
  editing: Upstream | null;
  defaults: Record<string, string>;
  onClose: () => void;
  onSaved: () => void;
}) {
  const [draft, setDraft] = useState<Draft>(() => draftFor(editing));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save() {
    setSaving(true);
    setError(null);
    const body: UpstreamInput = {
      name: draft.name.trim(),
      kind: draft.kind,
      base_url: draft.base_url.trim() || null,
      default_model: draft.default_model.trim() || null,
      allowed_models: splitList(draft.allowed_models),
      ...(draft.drop_params === null ? {} : { drop_unsupported_params: draft.drop_params }),
    };
    if (!editing || draft.api_key.trim()) body.api_key = draft.api_key.trim();
    try {
      if (editing) await updateUpstream(editing.name, body);
      else await createUpstream(body);
      onSaved();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={editing ? "Edit upstream" : "Add upstream"}
      subtitle="A frontier provider the gateway forwards masked requests to."
      className="max-w-lg"
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={save} loading={saving} disabled={!draft.name.trim()}>
            Save upstream
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Name" htmlFor="gw-name" required>
            <TextInput
              id="gw-name"
              value={draft.name}
              disabled={Boolean(editing)}
              placeholder="openai-prod"
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
            />
          </Field>
          <Field label="Provider" htmlFor="gw-kind">
            <Select
              id="gw-kind"
              value={draft.kind}
              onChange={(e) => setDraft({ ...draft, kind: e.target.value as UpstreamKind })}
            >
              {KINDS.map((k) => (
                <option key={k.value} value={k.value}>
                  {k.label}
                </option>
              ))}
            </Select>
          </Field>
        </div>
        <Field
          label="Base URL"
          htmlFor="gw-base"
          hint={
            draft.kind === "openai_compatible"
              ? "Required for an OpenAI-compatible provider."
              : undefined
          }
        >
          <TextInput
            id="gw-base"
            value={draft.base_url}
            placeholder={defaults[draft.kind] ?? "https://llm.example.com/v1"}
            onChange={(e) => setDraft({ ...draft, base_url: e.target.value })}
          />
        </Field>
        <Field
          label="API key"
          htmlFor="gw-key"
          hint={
            editing?.has_api_key
              ? "Leave empty to keep the stored key. Keys are encrypted and never shown again."
              : "Encrypted at rest and never shown again."
          }
        >
          <TextInput
            id="gw-key"
            type="password"
            autoComplete="off"
            value={draft.api_key}
            placeholder={editing?.api_key_hint ?? "sk-..."}
            onChange={(e) => setDraft({ ...draft, api_key: e.target.value })}
          />
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Default model" htmlFor="gw-model">
            <TextInput
              id="gw-model"
              value={draft.default_model}
              placeholder="gpt-4.1-mini"
              onChange={(e) => setDraft({ ...draft, default_model: e.target.value })}
            />
          </Field>
          <Field
            label="Allowed models"
            htmlFor="gw-allowed"
            hint="Comma separated, * wildcards. Empty = any."
          >
            <TextInput
              id="gw-allowed"
              value={draft.allowed_models}
              placeholder="gpt-4.1*, o4-mini"
              onChange={(e) => setDraft({ ...draft, allowed_models: e.target.value })}
            />
          </Field>
        </div>
        <Checkbox
          label="Drop sampling parameters the model rejects"
          hint="temperature / top_p / top_k on models that refuse them; reported in the response."
          checked={draft.drop_params ?? draft.kind === "anthropic"}
          onChange={(e) => setDraft({ ...draft, drop_params: e.target.checked })}
        />
        {error && <Alert tone="err">{error}</Alert>}
      </div>
    </Dialog>
  );
}

function Counts({ counts }: { counts: Record<string, number> }) {
  const { t } = useI18n();
  const entries = Object.entries(counts);
  if (entries.length === 0) return <Badge>{t("No personal data found")}</Badge>;
  return (
    <div className="flex flex-wrap gap-1.5" data-testid="gw-counts">
      {entries.map(([type, count]) => (
        <Badge key={type} tone="info">
          {type} × {count}
        </Badge>
      ))}
    </div>
  );
}

function Pane({ title, testId, children }: { title: string; testId: string; children: string }) {
  const { t } = useI18n();
  return (
    <div className="min-w-0">
      <div className="mb-1.5 text-xs font-medium text-muted-foreground">{t(title)}</div>
      <pre
        data-testid={testId}
        className="min-h-[8rem] whitespace-pre-wrap break-words rounded-md border border-border bg-muted/30 p-3 font-mono text-xs leading-6 text-foreground"
      >
        {children}
      </pre>
    </div>
  );
}

function Playground({
  upstreams,
  guardrailsAvailable,
}: {
  upstreams: Upstream[];
  guardrailsAvailable: boolean;
}) {
  const { t } = useI18n();
  const [selected, setSelected] = useState("");
  const [model, setModel] = useState("");
  const [prompt, setPrompt] = useState(SAMPLE);
  const [guardChoice, setGuard] = useState(true);
  const guard = guardrailsAvailable && guardChoice;
  const guardModels = useAsync("security/guardrails/models", getGuardrailModels);
  const classifiers = classifierDeployments(guardModels.data);
  const [classifierChoice, setClassifier] = useState("");
  const classifier = classifiers.includes(classifierChoice) ? classifierChoice : "";
  const [busy, setBusy] = useState<"preview" | "send" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dry, setDry] = useState<DryRun | null>(null);
  const [answer, setAnswer] = useState<GatewayCompletion | null>(null);
  const [copied, setCopied] = useState(false);

  const name = upstreams.some((u) => u.name === selected) ? selected : (upstreams[0]?.name ?? "");
  const current = upstreams.find((u) => u.name === name);
  const effectiveModel = model.trim() || current?.default_model || "";
  const blocked = !name || !prompt.trim() || busy !== null;

  function body(): GatewayChatBody {
    return {
      ...(model.trim() ? { model: model.trim() } : {}),
      messages: [{ role: "user", content: prompt }],
      ...(guard
        ? {
            adbi: {
              guardrails: { checks: GUARD_CHECKS, ...(classifier ? { model: classifier } : {}) },
            },
          }
        : {}),
    };
  }

  async function run(mode: "preview" | "send") {
    setBusy(mode);
    setError(null);
    setAnswer(null);
    try {
      const request = body();
      setDry(await dryRunUpstream(name, request));
      if (mode === "send") setAnswer(await gatewayChat(name, request));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(null);
    }
  }

  const snippet = sdkSnippet(name, effectiveModel);

  return (
    <>
      <Card title="Playground" subtitle="See exactly what leaves your perimeter and what comes back.">
        <div className="grid gap-3 md:grid-cols-[1fr_1fr_auto]">
          <Field label="Upstream" htmlFor="gw-pg-upstream">
            <Select id="gw-pg-upstream" value={name} onChange={(e) => setSelected(e.target.value)}>
              {upstreams.map((u) => (
                <option key={u.name} value={u.name}>
                  {u.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Model" htmlFor="gw-pg-model">
            <TextInput
              id="gw-pg-model"
              value={model}
              placeholder={current?.default_model ?? "gpt-4.1-mini"}
              onChange={(e) => setModel(e.target.value)}
            />
          </Field>
          <div className="flex items-end pb-2.5">
            <Checkbox
              label="Block prompt injection"
              checked={guard}
              disabled={!guardrailsAvailable}
              hint={guardrailsAvailable ? undefined : "Guardrails are not available on this server."}
              onChange={(e) => setGuard(e.target.checked)}
            />
          </div>
        </div>
        {guard && classifiers.length > 0 && (
          <Field
            label="Guardrail classifier"
            htmlFor="gw-pg-classifier"
            hint="A deployed classifier scores the prompt on top of the heuristics. If it cannot answer, the heuristics decide."
            className="mt-3"
          >
            <Select
              id="gw-pg-classifier"
              value={classifier}
              onChange={(e) => setClassifier(e.target.value)}
            >
              <option value="">{t("Heuristics only")}</option>
              {classifiers.map((deployment) => (
                <option key={deployment} value={deployment}>
                  {deployment}
                </option>
              ))}
            </Select>
          </Field>
        )}
        <Field label="Prompt" htmlFor="gw-pg-prompt" className="mt-3">
          <TextArea
            id="gw-pg-prompt"
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </Field>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            onClick={() => run("preview")}
            loading={busy === "preview"}
            disabled={blocked}
          >
            <ShieldCheck className="h-4 w-4" />
            {t("Preview masked request")}
          </Button>
          <Button onClick={() => run("send")} loading={busy === "send"} disabled={blocked}>
            <Send className="h-4 w-4" />
            {t("Send through gateway")}
          </Button>
          {dry && <Counts counts={dry.masked_counts} />}
        </div>
        {error && (
          <Alert tone="err" className="mt-3">
            {error}
          </Alert>
        )}
        {dry && (
          <>
            <div className="mt-4 grid gap-4 md:grid-cols-2">
              <Pane title="Sent to provider" testId="gw-sent">
                {sentText(dry)}
              </Pane>
              <Pane title="Returned to you" testId="gw-returned">
                {answer
                  ? (answer.choices[0]?.message.content ?? "")
                  : t("Preview only: nothing was sent to the provider.")}
              </Pane>
            </div>
            <p className="mt-2 truncate text-xs text-muted-foreground">
              {dry.request.method} {dry.request.url} · {dry.model}
            </p>
            {answer?.adbi_gateway.timing_ms && <TimingBar timing={answer.adbi_gateway.timing_ms} />}
          </>
        )}
      </Card>

      <Card
        title="Use it from your code"
        subtitle="Any OpenAI SDK works: point base_url at the gateway."
        actions={
          <IconButton
            label="Copy snippet"
            onClick={() => {
              void navigator.clipboard?.writeText(snippet);
              setCopied(true);
            }}
          >
            <Copy className="h-4 w-4" />
          </IconButton>
        }
      >
        <pre className="scroll-thin overflow-x-auto rounded-md border border-border bg-muted/30 p-3 font-mono text-xs leading-6 text-foreground">
          {snippet}
        </pre>
        {copied && <p className="mt-1.5 text-xs text-muted-foreground">{t("Copied")}</p>}
      </Card>
    </>
  );
}

export function Gateway({ active }: { active: boolean }) {
  const { t } = useI18n();
  const list = useAsync(active ? "security-gateway-upstreams" : "", listUpstreams);
  const upstreams = list.data?.upstreams ?? null;
  const [dialog, setDialog] = useState<{ editing: Upstream | null } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [tab, setTab] = useState<"gateway" | "latency">("gateway");

  async function remove(upstream: Upstream) {
    if (!window.confirm(t("Delete upstream {name}?").replace("{name}", upstream.name))) return;
    setActionError(null);
    try {
      await deleteUpstream(upstream.name);
      list.reload();
    } catch (err) {
      setActionError(errorText(err));
    }
  }

  const columns: Column<Upstream>[] = [
    {
      key: "name",
      header: "Name",
      sortAccessor: (u) => u.name,
      render: (u) => <span className="font-medium text-foreground">{u.name}</span>,
    },
    {
      key: "kind",
      header: "Provider",
      sortAccessor: (u) => u.kind,
      render: (u) => <Badge>{KIND_LABEL[u.kind] ?? u.kind}</Badge>,
    },
    {
      key: "base_url",
      header: "Base URL",
      render: (u) => <span className="font-mono text-xs text-muted-foreground">{u.base_url}</span>,
    },
    {
      key: "default_model",
      header: "Default model",
      render: (u) => u.default_model ?? <span className="text-muted-foreground">—</span>,
    },
    {
      key: "allowed",
      header: "Allowed models",
      render: (u) =>
        u.allowed_models.length ? (
          <span className="text-xs">{u.allowed_models.join(", ")}</span>
        ) : (
          <span className="text-xs text-muted-foreground">{t("Any model")}</span>
        ),
    },
    {
      key: "key",
      header: "API key",
      render: (u) =>
        u.has_api_key ? (
          <Badge tone="ok">{u.api_key_hint ?? t("Key stored")}</Badge>
        ) : (
          <Badge tone="warn">{t("No key")}</Badge>
        ),
    },
    {
      key: "actions",
      header: "",
      className: "w-24 text-right",
      render: (u) => (
        <div className="flex justify-end gap-1">
          <IconButton label="Edit upstream" onClick={() => setDialog({ editing: u })}>
            <Pencil className="h-4 w-4" />
          </IconButton>
          <IconButton label="Delete upstream" onClick={() => void remove(u)}>
            <Trash2 className="h-4 w-4" />
          </IconButton>
        </div>
      ),
    },
  ];

  return (
    <div className="space-y-5">
      <PageHeader
        title="Privacy gateway"
        subtitle="Send prompts to any frontier model with personal data masked and restored."
        actions={
          <Button onClick={() => setDialog({ editing: null })}>
            <Plus className="h-4 w-4" />
            {t("Add upstream")}
          </Button>
        }
      />
      <Segmented
        value={tab}
        onChange={setTab}
        options={[
          { value: "gateway", label: "Gateway" },
          { value: "latency", label: "Latency" },
        ]}
      />
      {tab === "latency" && <GatewayLatency active={active} upstreams={upstreams ?? []} />}
      {tab === "gateway" && list.data && !list.data.encryption_configured && (
        <Alert tone="warn">
          {t(
            "API_KEY_ENCRYPTION_KEY is not set: provider keys cannot be stored until it is configured.",
          )}
        </Alert>
      )}
      {tab === "gateway" && actionError && <Alert tone="err">{actionError}</Alert>}
      {tab === "gateway" && <Card
        title="Upstreams"
        subtitle="Frontier providers this workspace may reach through the gateway."
      >
        <Table
          columns={columns}
          rows={upstreams}
          getRowKey={(u) => u.id}
          loading={list.loading}
          error={list.error}
          emptyLabel="No upstreams yet"
          emptyDescription="Add a provider to start sending masked requests to it."
        />
      </Card>}
      {tab === "gateway" && upstreams && upstreams.length > 0 && <Playground
          upstreams={upstreams}
          guardrailsAvailable={list.data?.guardrails_available ?? false}
        />}
      {dialog && (
        <UpstreamDialog
          editing={dialog.editing}
          defaults={list.data?.default_base_urls ?? {}}
          onClose={() => setDialog(null)}
          onSaved={() => {
            setDialog(null);
            list.reload();
          }}
        />
      )}
    </div>
  );
}
