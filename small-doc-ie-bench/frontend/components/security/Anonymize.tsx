"use client";

import { useMemo, useState, type ReactNode } from "react";
import { Copy, EyeOff, RotateCcw } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { readSampleText, SamplePicker } from "../patterns/SamplePicker";
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  Field,
  Select,
  TextArea,
  TextInput,
} from "../ui";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import {
  anonymize,
  deanonymize,
  getAnonymizeOptions,
  type AnonymizeOperator,
  type AnonymizeResult,
  type AnonymizedItem,
  type OperatorConfig,
} from "@/lib/api/security_anonymize";

const FALLBACK_TYPES = ["EMAIL", "IBAN", "CREDIT_CARD", "NATIONAL_ID", "PHONE", "IP_ADDRESS"];
const OPERATORS: AnonymizeOperator[] = ["placeholder", "mask", "redact", "hash", "pseudonymize"];
const REVERSIBLE = new Set<AnonymizeOperator>(["placeholder", "hash", "pseudonymize"]);
const OPERATOR_LABELS: Record<AnonymizeOperator, string> = {
  placeholder: "Placeholder",
  mask: "Mask",
  redact: "Redact",
  hash: "Hash",
  pseudonymize: "Pseudonymize",
};

const SAMPLE =
  "Bonjour, je suis joignable au 06 12 34 56 78 ou par mail a jane.doe@acme.fr. " +
  "Merci de virer le solde sur FR14 2004 1010 0505 0001 3M02 606.";

interface TypeRow {
  enabled: boolean;
  /** "" = use the default operator. */
  op: AnonymizeOperator | "";
  keepLast: number;
}

interface Segment {
  text: string;
  item?: AnonymizedItem;
}

const isTextSample = (sample: { kind: string }) => sample.kind === "text";

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Split `text` into plain/highlighted segments for [start, end) ranges.
 * Offsets are Python code points, so slice by code point, not UTF-16 unit. */
function segments(text: string, ranges: { start: number; end: number; item: AnonymizedItem }[]) {
  const chars = Array.from(text);
  const slice = (a: number, b?: number) => chars.slice(a, b).join("");
  const out: Segment[] = [];
  let cursor = 0;
  for (const range of ranges) {
    if (range.start > cursor) out.push({ text: slice(cursor, range.start) });
    out.push({ text: slice(range.start, range.end), item: range.item });
    cursor = range.end;
  }
  if (cursor < chars.length) out.push({ text: slice(cursor) });
  return out;
}

/** Offsets of each replacement in the anonymized text (items carry original offsets). */
export function afterRanges(items: AnonymizedItem[]) {
  let delta = 0;
  return items.map((item) => {
    const length = Array.from(item.replacement).length;
    const start = item.start + delta;
    delta += length - (item.end - item.start);
    return { start, end: start + length, item };
  });
}

function Highlighted({ parts, tone }: { parts: Segment[]; tone: "before" | "after" }) {
  return (
    <div className="min-h-[8rem] whitespace-pre-wrap break-words rounded-md border border-border bg-muted/30 p-3 font-mono text-xs leading-6 text-foreground">
      {parts.map((part, index) =>
        part.item ? (
          <mark
            key={index}
            title={`${part.item.type} · ${part.item.operator}`}
            data-testid={tone === "after" ? "replacement" : undefined}
            className={
              tone === "after"
                ? "rounded bg-accent/15 px-0.5 text-accent"
                : "rounded bg-amber-500/15 px-0.5 text-foreground line-through decoration-amber-500/60"
            }
          >
            {part.text || "∅"}
          </mark>
        ) : (
          <span key={index}>{part.text}</span>
        ),
      )}
    </div>
  );
}

export function Anonymize({ active }: { active: boolean }) {
  const { t } = useI18n();
  const options = useAsync(active ? "security-anonymize-options" : "", getAnonymizeOptions);
  const entityTypes = options.data?.entity_types ?? FALLBACK_TYPES;
  const reversibleAvailable = options.data?.reversible_available ?? true;

  const [text, setText] = useState(SAMPLE);
  const [defaultOp, setDefaultOp] = useState<AnonymizeOperator>("placeholder");
  const [rows, setRows] = useState<Record<string, TypeRow>>({});
  const [reversible, setReversible] = useState(true);
  const [ttlMinutes, setTtlMinutes] = useState(15);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ source: string; data: AnonymizeResult } | null>(null);

  const [answer, setAnswer] = useState("");
  const [vaultToken, setVaultToken] = useState("");
  const [restoring, setRestoring] = useState(false);
  const [restoreError, setRestoreError] = useState<string | null>(null);
  const [restored, setRestored] = useState<{ text: string; restored: number } | null>(null);

  const rowFor = (type: string): TypeRow => rows[type] ?? { enabled: true, op: "", keepLast: 4 };
  const updateRow = (type: string, patch: Partial<TypeRow>) =>
    setRows((prev) => ({ ...prev, [type]: { ...rowFor(type), ...patch } }));

  async function run() {
    setRunning(true);
    setError(null);
    try {
      const enabled = entityTypes.filter((type) => rowFor(type).enabled);
      const operators: Record<string, OperatorConfig> = {};
      for (const type of enabled) {
        const row = rowFor(type);
        const op = row.op || defaultOp;
        if (row.op || op === "mask") operators[type] = { op, keep_last: row.keepLast };
      }
      const data = await anonymize({
        text,
        entity_types: enabled.length === entityTypes.length ? undefined : enabled,
        operators,
        default_operator: { op: defaultOp },
        reversible: reversible && reversibleAvailable,
        ttl_seconds: Math.round(ttlMinutes * 60),
      });
      setResult({ source: text, data });
      setVaultToken(data.vault_token ?? "");
      setRestored(null);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setRunning(false);
    }
  }

  async function restore() {
    setRestoring(true);
    setRestoreError(null);
    try {
      setRestored(await deanonymize(answer, vaultToken.trim()));
    } catch (err) {
      setRestoreError(errorText(err));
    } finally {
      setRestoring(false);
    }
  }

  const before = useMemo(
    () =>
      result
        ? segments(
            result.source,
            result.data.items.map((item) => ({ start: item.start, end: item.end, item })),
          )
        : [],
    [result],
  );
  const after = useMemo(
    () => (result ? segments(result.data.text, afterRanges(result.data.items)) : []),
    [result],
  );
  const counts = useMemo(() => {
    const byType: Record<string, number> = {};
    for (const item of result?.data.items ?? []) byType[item.type] = (byType[item.type] ?? 0) + 1;
    return byType;
  }, [result]);

  const opSelect = (value: string, onChange: (v: string) => void, label: string, allowDefault: boolean): ReactNode => (
    <Select
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="h-8 text-xs"
    >
      {allowDefault && <option value="">{t("Default")}</option>}
      {OPERATORS.map((op) => (
        <option key={op} value={op}>
          {t(OPERATOR_LABELS[op])}
        </option>
      ))}
    </Select>
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title="Anonymize"
        subtitle="Mask, redact or pseudonymize personal data, reversibly."
        actions={
          <Button onClick={() => void run()} loading={running} disabled={!text.trim()}>
            <EyeOff className="h-4 w-4" />
            {t("Anonymize text")}
          </Button>
        }
      />

      <div className="grid gap-5 lg:grid-cols-3">
        <Card
          title="Input"
          subtitle="Text sent to the anonymizer. Nothing is stored unless reversible mode is on."
          className="lg:col-span-2"
          actions={
            <SamplePicker
              use="anonymize"
              filter={isTextSample}
              onSelect={async (file) => setText(await readSampleText(file))}
            />
          }
        >
          <TextArea
            aria-label="Text to anonymize"
            rows={8}
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </Card>

        <Card title="Settings">
          <div className="space-y-4">
            <Field label="Default operator" htmlFor="anonymize-default-op">
              <Select
                id="anonymize-default-op"
                value={defaultOp}
                onChange={(e) => setDefaultOp(e.target.value as AnonymizeOperator)}
              >
                {OPERATORS.map((op) => (
                  <option key={op} value={op}>
                    {t(OPERATOR_LABELS[op])}
                  </option>
                ))}
              </Select>
            </Field>
            <Checkbox
              label="Reversible"
              hint="Keep the mapping in an encrypted, short-lived vault so a model answer can be restored."
              checked={reversible && reversibleAvailable}
              disabled={!reversibleAvailable}
              onChange={(e) => setReversible(e.target.checked)}
            />
            {!reversibleAvailable && (
              <Alert tone="warn">
                {t("Reversible mode needs API_KEY_ENCRYPTION_KEY on the server.")}
              </Alert>
            )}
            {reversible && reversibleAvailable && (
              <Field label="Vault lifetime (minutes)" htmlFor="anonymize-ttl">
                <TextInput
                  id="anonymize-ttl"
                  type="number"
                  min={1}
                  max={1440}
                  value={ttlMinutes}
                  onChange={(e) => setTtlMinutes(Math.min(1440, Math.max(1, Number(e.target.value) || 1)))}
                />
              </Field>
            )}
            {options.data && !options.data.hash_salt_configured && (
              <p className="text-xs text-muted-foreground">
                {t("No hash salt configured: hashes and pseudonyms change when the server restarts.")}
              </p>
            )}
          </div>
        </Card>
      </div>

      <Card title="Operators per entity type" subtitle="Mask, redact and other non-reversible operators are never restored." bodyClassName="px-0 pb-2">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border text-left text-xs text-muted-foreground">
                <th className="px-6 py-2 font-medium">{t("Entity type")}</th>
                <th className="px-3 py-2 font-medium">{t("Detect")}</th>
                <th className="px-3 py-2 font-medium">{t("Operator")}</th>
                <th className="px-3 py-2 font-medium">{t("Visible chars")}</th>
                <th className="px-6 py-2 font-medium">{t("Restorable")}</th>
              </tr>
            </thead>
            <tbody>
              {entityTypes.map((type) => {
                const row = rowFor(type);
                const op = row.op || defaultOp;
                return (
                  <tr key={type} className="border-b border-border/60 last:border-0">
                    <td className="px-6 py-2 font-mono text-xs text-foreground">
                      {type}
                      {result && counts[type] ? (
                        <Badge tone="info" className="ml-2">{counts[type]}</Badge>
                      ) : null}
                    </td>
                    <td className="px-3 py-2">
                      <Checkbox
                        label=""
                        aria-label={t("Detect {type}", { type })}
                        checked={row.enabled}
                        onChange={(e) => updateRow(type, { enabled: e.target.checked })}
                      />
                    </td>
                    <td className="w-48 px-3 py-2">
                      {opSelect(row.op, (v) => updateRow(type, { op: v as AnonymizeOperator | "" }), t("Operator for {type}", { type }), true)}
                    </td>
                    <td className="w-32 px-3 py-2">
                      {op === "mask" ? (
                        <TextInput
                          type="number"
                          min={0}
                          max={64}
                          aria-label={t("Visible chars for {type}", { type })}
                          className="h-8 text-xs"
                          value={row.keepLast}
                          onChange={(e) => updateRow(type, { keepLast: Math.max(0, Number(e.target.value) || 0) })}
                        />
                      ) : (
                        <span className="text-xs text-muted-foreground">—</span>
                      )}
                    </td>
                    <td className="px-6 py-2">
                      <Badge tone={REVERSIBLE.has(op) ? "ok" : "neutral"}>
                        {REVERSIBLE.has(op) ? t("Yes") : t("No")}
                      </Badge>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {error && <Alert>{error}</Alert>}

      <Card
        title="Before / after"
        subtitle={
          result
            ? t("{count} values replaced", { count: result.data.items.length })
            : undefined
        }
        actions={
          result ? (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => void navigator.clipboard?.writeText(result.data.text)}
            >
              <Copy className="h-3.5 w-3.5" />
              {t("Copy anonymized text")}
            </Button>
          ) : undefined
        }
      >
        {result ? (
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <p className="mb-1.5 text-xs font-medium text-muted-foreground">{t("Original")}</p>
              <Highlighted parts={before} tone="before" />
            </div>
            <div>
              <p className="mb-1.5 text-xs font-medium text-muted-foreground">{t("Anonymized")}</p>
              <Highlighted parts={after} tone="after" />
            </div>
          </div>
        ) : (
          <EmptyState
            title="No result yet"
            description="Run the anonymizer to compare the original and anonymized text side by side."
          />
        )}
        {result?.data.vault_token && (
          <p className="mt-4 text-xs text-muted-foreground">
            {t("Vault token")}: <code className="font-mono text-foreground">{result.data.vault_token}</code>
            {result.data.expires_at && (
              <> · {t("expires {time}", { time: new Date(result.data.expires_at * 1000).toLocaleTimeString() })}</>
            )}
          </p>
        )}
      </Card>

      <Card
        title="Restore a model answer"
        subtitle="Paste an LLM answer that kept the placeholders; the original values are put back."
      >
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-3">
            <Field label="Vault token" htmlFor="anonymize-vault-token">
              <TextInput
                id="anonymize-vault-token"
                value={vaultToken}
                placeholder="vlt_…"
                onChange={(e) => setVaultToken(e.target.value)}
              />
            </Field>
            <TextArea
              aria-label="Model answer"
              rows={6}
              placeholder="Model answer containing [EMAIL_1], [PHONE_1]…"
              value={answer}
              onChange={(e) => setAnswer(e.target.value)}
            />
            <Button
              variant="secondary"
              onClick={() => void restore()}
              loading={restoring}
              disabled={!answer.trim() || !vaultToken.trim()}
            >
              <RotateCcw className="h-4 w-4" />
              {t("Restore")}
            </Button>
          </div>
          <div>
            <p className="mb-1.5 text-xs font-medium text-muted-foreground">
              {restored ? t("{count} values restored", { count: restored.restored }) : t("Restored text")}
            </p>
            <div
              data-testid="restored-text"
              className="min-h-[8rem] whitespace-pre-wrap break-words rounded-md border border-border bg-muted/30 p-3 font-mono text-xs leading-6 text-foreground"
            >
              {restored?.text ?? ""}
            </div>
            {restoreError && <Alert className="mt-3">{restoreError}</Alert>}
          </div>
        </div>
      </Card>
    </div>
  );
}
