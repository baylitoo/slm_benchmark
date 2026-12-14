"use client";

import { useState } from "react";
import { ApiUnavailable, ModelLoading, chatCompletion } from "@/lib/api";
import {
  highlightSegments,
  tryParse,
  tryPiiDetect,
  type ParseTryResult,
  type PiiSpan,
} from "@/lib/api/onboarding";
import { useI18n } from "@/lib/i18n";
import { Alert, Button, Select, TextArea } from "../../ui";

export const SAMPLE_PII_TEXT =
  "Please contact Marie Dubois at marie.dubois@example.com or +33 6 12 34 56 78 about invoice FR-2291.";

export const SAMPLE_PARSE_TEXT = [
  "INVOICE FR-2291",
  "Date: 2026-11-30",
  "Bill to: Example Industries, 12 rue de la Paix, Paris",
  "1 x Annual support plan    1,200.00 EUR",
  "Total due: 1,200.00 EUR",
].join("\n");

function errorText(e: unknown, t: (s: string) => string): string {
  if (e instanceof ApiUnavailable) return t("This endpoint is not available on this server.");
  return e instanceof Error ? e.message : t("Request failed");
}

function TryShell({ children }: { children: React.ReactNode }) {
  return <div className="mt-3 space-y-3 rounded-md border border-border bg-muted/30 p-3">{children}</div>;
}

export function TryPii({ onDone }: { onDone: () => void }) {
  const { t } = useI18n();
  const [text, setText] = useState(SAMPLE_PII_TEXT);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ text: string; spans: PiiSpan[] } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const spans = await tryPiiDetect(text);
      setResult({ text, spans });
      onDone();
    } catch (e) {
      setError(errorText(e, t));
    } finally {
      setBusy(false);
    }
  };

  return (
    <TryShell>
      <TextArea
        aria-label={t("Sample text")}
        rows={2}
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <Button size="sm" onClick={run} loading={busy} disabled={!text.trim()}>
        Detect PII
      </Button>
      {error && <Alert>{error}</Alert>}
      {result && (
        <div data-testid="pii-result" className="space-y-1">
          <p className="text-xs text-muted-foreground">
            {t(result.spans.length === 1 ? "{count} entity found" : "{count} entities found", {
              count: result.spans.length,
            })}
          </p>
          <p className="rounded-md border border-border bg-card px-3 py-2 text-sm leading-7 text-foreground">
            {highlightSegments(result.text, result.spans).map((seg, i) =>
              seg.type ? (
                <mark
                  key={i}
                  data-pii-type={seg.type}
                  title={seg.type}
                  className="rounded bg-accent/15 px-1 text-foreground"
                >
                  {seg.text}
                  <span className="ml-1 align-middle text-[10px] font-medium uppercase tracking-wide text-accent">
                    {seg.type}
                  </span>
                </mark>
              ) : (
                <span key={i}>{seg.text}</span>
              ),
            )}
          </p>
        </div>
      )}
    </TryShell>
  );
}

export function TryParse({ onDone }: { onDone: () => void }) {
  const { t } = useI18n();
  const [text, setText] = useState(SAMPLE_PARSE_TEXT);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ParseTryResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await tryParse(text));
      onDone();
    } catch (e) {
      setError(errorText(e, t));
    } finally {
      setBusy(false);
    }
  };

  return (
    <TryShell>
      <p className="text-xs text-muted-foreground">
        {t("This text is turned into a one-page PDF in your browser, then parsed by the server.")}
      </p>
      <TextArea
        aria-label={t("Sample document text")}
        rows={5}
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="font-mono text-xs"
      />
      <Button size="sm" onClick={run} loading={busy} disabled={!text.trim()}>
        Parse sample PDF
      </Button>
      {error && <Alert>{error}</Alert>}
      {result && (
        <div data-testid="parse-result" className="space-y-1">
          <p className="text-xs text-muted-foreground">
            {t("{pages} page parsed with {strategy}", { pages: result.pageCount, strategy: result.strategy || "default" })}
            {result.latencyMs != null && ` · ${Math.round(result.latencyMs)} ms`}
          </p>
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-border bg-card px-3 py-2 text-xs text-foreground">
            {result.text || t("No text came back.")}
          </pre>
        </div>
      )}
    </TryShell>
  );
}

export function TryChat({ models, onDone }: { models: string[]; onDone: () => void }) {
  const { t } = useI18n();
  const [model, setModel] = useState(models[0] ?? "");
  const [busy, setBusy] = useState(false);
  const [reply, setReply] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (models.length === 0) {
    return (
      <TryShell>
        <p className="text-xs text-muted-foreground">{t("Deploy a chat model first, then try it from here.")}</p>
      </TryShell>
    );
  }

  const run = async () => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res = await chatCompletion(model || models[0], [
        { role: "user", content: "In one short sentence, say hello and what you can help with." },
      ]);
      setReply(res.choices?.[0]?.message?.content?.trim() || "");
      onDone();
    } catch (e) {
      if (e instanceof ModelLoading) {
        setNotice(t("The model is starting. Try again in about {seconds}s.", { seconds: Math.ceil(e.etaSeconds) }));
      } else {
        setError(errorText(e, t));
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <TryShell>
      <div className="flex flex-wrap items-center gap-2">
        <Select
          aria-label={t("Model")}
          value={model}
          onChange={(e) => setModel(e.target.value)}
          className="h-8 w-auto text-xs"
        >
          {models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </Select>
        <Button size="sm" onClick={run} loading={busy}>
          Send test message
        </Button>
      </div>
      {notice && <Alert tone="info">{notice}</Alert>}
      {error && <Alert>{error}</Alert>}
      {reply !== null && (
        <p className="rounded-md border border-border bg-card px-3 py-2 text-sm text-foreground">
          {reply || t("The model returned an empty reply.")}
        </p>
      )}
    </TryShell>
  );
}
