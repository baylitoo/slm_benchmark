"use client";

import { useMemo, useState } from "react";
import { FileCheck2, Plus, ShieldCheck, Trash2 } from "lucide-react";
import { PageHeader } from "../patterns/PageHeader";
import { SamplePicker } from "../patterns/SamplePicker";
import { groundTruthUrl, type Sample } from "@/lib/samples";
import { StatTile } from "../patterns/StatTile";
import { Table, type Column } from "../patterns/Table";
import {
  Alert,
  Badge,
  Button,
  Card,
  EmptyState,
  Field,
  IconButton,
  Segmented,
  Select,
  TextArea,
  TextInput,
  type BadgeTone,
} from "../ui";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { getDeployments, getStore } from "@/lib/api/serving";
import { isLiveDeployment, modelPickerOptions } from "@/lib/api/helpers";
import {
  partitionVerifierDeployments,
  verifyAnswer,
  verifyExtraction,
  type ClaimVerdict,
  type ExtractionVerifyResult,
  type FieldGrounding,
  type VerifiedClaim,
  type VerifyMethod,
  type VerifyResult,
  type VerifySource,
} from "@/lib/api/security_verify";

type Mode = "answer" | "extraction";

const VERDICT_TONE: Record<ClaimVerdict, BadgeTone> = {
  supported: "ok",
  contradicted: "err",
  unsupported: "warn",
};

const VERDICT_LABEL: Record<ClaimVerdict, string> = {
  supported: "Supported",
  contradicted: "Contradicted",
  unsupported: "Unsupported",
};

const CLAIM_CLASS: Record<ClaimVerdict, string> = {
  supported: "bg-emerald-500/10 decoration-emerald-500 hover:bg-emerald-500/20",
  contradicted: "bg-rose-500/10 decoration-rose-500 hover:bg-rose-500/20",
  unsupported: "bg-amber-500/10 decoration-amber-500 hover:bg-amber-500/20",
};

const VERIFY_TYPES = new Set(["invoice", "contract", "email"]);
const isVerifySample = (sample: Sample) =>
  VERIFY_TYPES.has(sample.document_type) &&
  (sample.kind === "text" || sample.uses.includes("extract"));

/** A sample's text and its ground-truth fields, the two halves of a verification. */
export async function loadSampleTruth(
  sample?: Sample,
): Promise<{ id: string; text: string; fields: Record<string, unknown> } | null> {
  if (!sample) return null;
  const response = await fetch(groundTruthUrl(sample));
  if (!response.ok) throw new Error(`Sample ${sample.id} unavailable (${response.status})`);
  const truth = (await response.json()) as { text?: string; fields?: Record<string, unknown> };
  return { id: sample.id, text: truth.text ?? "", fields: truth.fields ?? {} };
}

/** One sentence per scalar field, so each becomes a claim to check. */
export function answerFromFields(fields: Record<string, unknown>): string {
  return Object.entries(fields)
    .filter(([, value]) => ["string", "number"].includes(typeof value))
    .map(([key, value]) => {
      const name = key.replace(/_/g, " ");
      return `${name.charAt(0).toUpperCase()}${name.slice(1)}: ${String(value)}.`;
    })
    .join(" ");
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function Verify({ active: _active }: { active: boolean }) {
  const [mode, setMode] = useState<Mode>("answer");
  return (
    <div>
      <PageHeader
        title="Answer verification"
        subtitle="Check model answers against their sources and flag unsupported claims."
        actions={
          <Segmented<Mode>
            value={mode}
            onChange={setMode}
            options={[
              { value: "answer", label: "Answer", icon: ShieldCheck },
              { value: "extraction", label: "Extraction", icon: FileCheck2 },
            ]}
          />
        }
      />
      {mode === "answer" ? <AnswerVerify /> : <ExtractionVerify />}
    </div>
  );
}

function unusedSourceId(sources: VerifySource[]): string {
  const taken = new Set(sources.map((s) => s.id.trim()));
  let n = sources.length + 1;
  while (taken.has(`source-${n}`)) n += 1;
  return `source-${n}`;
}

function AnswerVerify() {
  const { t } = useI18n();
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<VerifySource[]>([{ id: "source-1", text: "" }]);
  const [method, setMethod] = useState<VerifyMethod>("auto");
  const [judge, setJudge] = useState("");
  const [nliModel, setNliModel] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [submitted, setSubmitted] = useState<VerifySource[]>([]);
  const [selected, setSelected] = useState<number | null>(null);

  const deployments = useAsync("verify-deployments", getDeployments);
  const store = useAsync("store", getStore);
  const { rerankers, judges } = useMemo(
    () => partitionVerifierDeployments((deployments.data ?? []).filter(isLiveDeployment), store.data),
    [deployments.data, store.data],
  );
  const judgeOptions = useMemo(() => modelPickerOptions(judges), [judges]);
  const rerankerOptions = useMemo(() => modelPickerOptions(rerankers), [rerankers]);

  const filledSources = sources
    .filter((s) => s.text.trim())
    .map((s, i) => ({ id: s.id.trim() || `source-${i + 1}`, text: s.text }));
  const duplicateIds = new Set(filledSources.map((s) => s.id)).size !== filledSources.length;
  const canRun =
    answer.trim().length > 0 && filledSources.length > 0 && !duplicateIds && !running;

  async function run() {
    setRunning(true);
    setError(null);
    setSelected(null);
    try {
      const res = await verifyAnswer({
        answer,
        sources: filledSources,
        method,
        model: judge || undefined,
        nli_model: nliModel || undefined,
      });
      setResult(res);
      setSubmitted(filledSources);
      setSelected(res.claims.find((c) => c.verdict !== "supported")?.index ?? null);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setRunning(false);
    }
  }

  async function loadSample(_file: File, sample?: Sample) {
    const truth = await loadSampleTruth(sample);
    if (!truth) return;
    setAnswer(answerFromFields(truth.fields));
    setSources([{ id: truth.id, text: truth.text }]);
    setResult(null);
    setSelected(null);
    setError(null);
  }

  function updateSource(index: number, patch: Partial<VerifySource>) {
    setSources((prev) => prev.map((s, i) => (i === index ? { ...s, ...patch } : s)));
  }

  const selectedClaim = result?.claims.find((c) => c.index === selected) ?? null;

  return (
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <Card
        title="Answer and sources"
        subtitle="Paste the model answer and the passages it should rely on."
        bodyClassName="space-y-4"
        actions={<SamplePicker filter={isVerifySample} onSelect={loadSample} />}
      >
        <Field label="Answer" htmlFor="verify-answer">
          <TextArea
            id="verify-answer"
            rows={5}
            value={answer}
            onChange={(e) => setAnswer(e.target.value)}
            placeholder="The answer produced by the model"
          />
        </Field>
        {sources.map((source, i) => (
          <div key={i} className="rounded-md border border-border p-3">
            <div className="mb-2 flex items-center gap-2">
              <TextInput
                aria-label="Source id"
                className="h-8 max-w-[220px] text-xs"
                value={source.id}
                onChange={(e) => updateSource(i, { id: e.target.value })}
              />
              <span className="flex-1" />
              {sources.length > 1 && (
                <IconButton
                  label="Remove source"
                  onClick={() => setSources((prev) => prev.filter((_, j) => j !== i))}
                >
                  <Trash2 className="h-4 w-4" />
                </IconButton>
              )}
            </div>
            <TextArea
              aria-label="Source text"
              rows={4}
              value={source.text}
              onChange={(e) => updateSource(i, { text: e.target.value })}
              placeholder="Source passage"
            />
          </div>
        ))}
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setSources((prev) => [...prev, { id: unusedSourceId(prev), text: "" }])}
        >
          <Plus className="h-4 w-4" />
          {t("Add source")}
        </Button>
        {duplicateIds && <Alert>{t("Source ids must be unique.")}</Alert>}
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="Method">
            <Select
              aria-label="Method"
              value={method}
              onChange={(e) => setMethod(e.target.value as VerifyMethod)}
            >
              <option value="auto">Auto (escalate)</option>
              <option value="lexical">Lexical</option>
              <option value="nli">NLI (reranker)</option>
              <option value="llm">LLM judge</option>
            </Select>
          </Field>
          <Field label="NLI model">
            <Select
              aria-label="NLI model"
              value={nliModel}
              onChange={(e) => setNliModel(e.target.value)}
            >
              <option value="">None</option>
              {rerankerOptions.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Judge model">
            <Select
              aria-label="Judge model"
              value={judge}
              onChange={(e) => setJudge(e.target.value)}
            >
              <option value="">None</option>
              {judgeOptions.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </Select>
          </Field>
        </div>
        <p className="text-xs text-muted-foreground">
          {t(
            "Auto checks figures and wording first, then sends only undecided claims to the NLI model, then to the judge.",
          )}
        </p>
        {error && <Alert>{error}</Alert>}
        <div className="flex justify-end">
          <Button onClick={run} disabled={!canRun} loading={running}>
            Verify
          </Button>
        </div>
      </Card>

      <div className="space-y-5">
        {!result ? (
          <Card>
            <EmptyState
              title="No verification yet"
              description="Each claim of the answer comes back as supported, contradicted or unsupported, with the source sentence that decides it."
              icon={<ShieldCheck className="h-5 w-5" />}
            />
          </Card>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <StatTile label="Grounded" value={`${Math.round(result.grounded_ratio * 100)}%`} />
              <StatTile label="Supported" value={result.counts.supported} />
              <StatTile label="Contradicted" value={result.counts.contradicted} />
              <StatTile label="Unsupported" value={result.counts.unsupported} />
            </div>
            {result.warnings?.map((w) => (
              <Alert key={w} tone="warn">
                {t("A model check failed; the cheaper verdict was kept: {error}", { error: w })}
              </Alert>
            ))}
            <Card title="Claims" subtitle="Click a claim to see its evidence.">
              {result.claims.length === 0 ? (
                <EmptyState title="No claims found in the answer" />
              ) : (
                <p className="text-sm leading-7 text-foreground" data-testid="verify-claims">
                  {result.claims.map((c) => (
                    <ClaimSpan
                      key={c.index}
                      claim={c}
                      selected={c.index === selected}
                      onSelect={() => setSelected(c.index)}
                    />
                  ))}
                </p>
              )}
            </Card>
            {selectedClaim && <ClaimDetail claim={selectedClaim} sources={submitted} />}
          </>
        )}
      </div>
    </div>
  );
}

function ClaimSpan({
  claim,
  selected,
  onSelect,
}: {
  claim: VerifiedClaim;
  selected: boolean;
  onSelect: () => void;
}) {
  const { t } = useI18n();
  return (
    <>
      <button
        type="button"
        onClick={onSelect}
        aria-pressed={selected}
        data-verdict={claim.verdict}
        title={t(VERDICT_LABEL[claim.verdict])}
        className={cn(
          "rounded px-0.5 text-left underline decoration-2 underline-offset-4 transition",
          CLAIM_CLASS[claim.verdict],
          selected && "ring-2 ring-accent/50",
        )}
      >
        {claim.text}
      </button>{" "}
    </>
  );
}

function ClaimDetail({ claim, sources }: { claim: VerifiedClaim; sources: VerifySource[] }) {
  const { t } = useI18n();
  return (
    <Card
      title="Evidence"
      actions={<Badge tone={VERDICT_TONE[claim.verdict]}>{VERDICT_LABEL[claim.verdict]}</Badge>}
      bodyClassName="space-y-3"
    >
      <p className="text-sm text-foreground">{claim.text}</p>
      <p className="text-xs text-muted-foreground">
        {t("Score {score} · checked by {method}", {
          score: claim.score.toFixed(2),
          method: claim.method,
        })}
      </p>
      {claim.evidence.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          {t("No passage in the sources backs this claim.")}
        </p>
      ) : (
        claim.evidence.map((e, i) => {
          const text = sources.find((s) => s.id === e.source_id)?.text ?? "";
          const inText = text.slice(e.start, e.end) === e.quote;
          return (
            <div
              key={i}
              data-testid="verify-evidence"
              className="rounded-md border border-border bg-muted/30 p-3 text-sm"
            >
              <div className="mb-1 text-xs font-medium text-muted-foreground">{e.source_id}</div>
              {inText ? (
                <p className="whitespace-pre-wrap text-muted-foreground">
                  {text.slice(Math.max(0, e.start - 160), e.start)}
                  <mark className="rounded bg-accent/15 px-0.5 text-foreground">{e.quote}</mark>
                  {text.slice(e.end, e.end + 160)}
                </p>
              ) : (
                <p className="text-foreground">{e.quote}</p>
              )}
            </div>
          );
        })
      )}
    </Card>
  );
}

function ExtractionVerify() {
  const { t } = useI18n();
  const [resultJson, setResultJson] = useState("");
  const [sourceText, setSourceText] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExtractionVerifyResult | null>(null);

  async function run() {
    setError(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(resultJson);
    } catch {
      setError(t("The extraction result is not valid JSON."));
      return;
    }
    setRunning(true);
    try {
      setResult(await verifyExtraction({ result: parsed, source_text: sourceText }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setRunning(false);
    }
  }

  async function loadSample(_file: File, sample?: Sample) {
    const truth = await loadSampleTruth(sample);
    if (!truth) return;
    setResultJson(JSON.stringify(truth.fields, null, 2));
    setSourceText(truth.text);
    setResult(null);
    setError(null);
  }

  const columns: Column<FieldGrounding>[] = [
    {
      key: "path",
      header: "Field",
      render: (f) => <span className="font-mono text-xs">{f.path}</span>,
      sortAccessor: (f) => f.path,
    },
    {
      key: "value",
      header: "Value",
      render: (f) => <span className="text-sm">{String(f.value)}</span>,
    },
    {
      key: "status",
      header: "Status",
      render: (f) => (
        <Badge tone={f.grounded ? "ok" : "warn"}>{f.grounded ? "Grounded" : "Not found"}</Badge>
      ),
      sortAccessor: (f) => (f.grounded ? 1 : 0),
    },
    {
      key: "confidence",
      header: "Confidence",
      render: (f) => <span className="tabular-nums">{f.confidence.toFixed(2)}</span>,
      sortAccessor: (f) => f.confidence,
    },
    {
      key: "evidence",
      header: "Evidence",
      render: (f) => (
        <span className="text-xs text-muted-foreground">{f.evidence[0]?.quote ?? "-"}</span>
      ),
    },
  ];

  return (
    <div className="space-y-5">
      <Card
        title="Extraction and source"
        subtitle="Check that every extracted value appears in the document text."
        bodyClassName="space-y-4"
        actions={<SamplePicker filter={isVerifySample} onSelect={loadSample} />}
      >
        <div className="grid gap-4 lg:grid-cols-2">
          <Field label="Extraction result (JSON)" htmlFor="verify-extraction">
            <TextArea
              id="verify-extraction"
              rows={10}
              className="font-mono text-xs"
              value={resultJson}
              onChange={(e) => setResultJson(e.target.value)}
              placeholder='{"invoice_number": "FA-2024-118", "total": 1250.0}'
            />
          </Field>
          <Field label="Source text" htmlFor="verify-extraction-source">
            <TextArea
              id="verify-extraction-source"
              rows={10}
              value={sourceText}
              onChange={(e) => setSourceText(e.target.value)}
              placeholder="Document text (OCR or parsed)"
            />
          </Field>
        </div>
        {error && <Alert>{error}</Alert>}
        <div className="flex items-center justify-between gap-3">
          <span className="text-sm text-muted-foreground">
            {result &&
              t("{grounded} of {total} fields grounded", {
                grounded: result.fields.filter((f) => f.grounded).length,
                total: result.fields.length,
              })}
          </span>
          <Button
            onClick={run}
            disabled={!resultJson.trim() || !sourceText.trim() || running}
            loading={running}
          >
            Verify
          </Button>
        </div>
      </Card>
      {result && (
        <Card>
          <Table
            columns={columns}
            rows={result.fields}
            getRowKey={(f) => f.path}
            emptyLabel="No values to check"
          />
        </Card>
      )}
    </div>
  );
}
