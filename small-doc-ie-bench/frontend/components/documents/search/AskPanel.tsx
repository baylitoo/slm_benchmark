"use client";

import { Fragment, useRef, useState } from "react";
import { MessageSquareText, Send } from "lucide-react";
import { Alert, Button, EmptyState, Field, Select, TextArea } from "@/components/ui";
import { askCollection, type AskResult } from "@/lib/api/documents_search";
import type { ModelPickerOption } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { HitCard } from "./HitCard";

interface Turn {
  question: string;
  result: AskResult | null;
  error: string | null;
}

/** Answer text with each [n] marker rendered as a button that focuses source n. */
export function AnswerText({
  answer,
  sourceCount,
  onCite,
}: {
  answer: string;
  sourceCount: number;
  onCite: (n: number) => void;
}) {
  const { t } = useI18n();
  const parts = answer.split(/(\[\d+\])/g);
  return (
    <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">
      {parts.map((part, i) => {
        const match = /^\[(\d+)\]$/.exec(part);
        const n = match ? Number(match[1]) : 0;
        if (!match || n < 1 || n > sourceCount) return <Fragment key={i}>{part}</Fragment>;
        return (
          <button
            key={i}
            type="button"
            onClick={() => onCite(n)}
            aria-label={t("Show source {n}", { n })}
            className="mx-0.5 inline-grid h-5 min-w-5 place-items-center rounded bg-accent/10 px-1 align-text-top text-[11px] font-semibold text-accent hover:bg-accent/20"
          >
            {n}
          </button>
        );
      })}
    </p>
  );
}

function TurnView({ turn }: { turn: Turn }) {
  const { t } = useI18n();
  const [focused, setFocused] = useState<number | null>(null);
  const refs = useRef<Map<number, HTMLDivElement>>(new Map());
  const result = turn.result;

  function cite(n: number) {
    setFocused(n);
    refs.current.get(n)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <div className="space-y-3">
      <div className="ml-auto max-w-[80%] rounded-lg bg-muted px-3 py-2 text-sm text-foreground">
        {turn.question}
      </div>
      {turn.error && <Alert>{turn.error}</Alert>}
      {result?.warnings.map((w) => (
        <Alert key={w} tone="warn">
          {w}
        </Alert>
      ))}
      {result?.refused && <Alert tone="info">{result.reason ?? t("No answer")}</Alert>}
      {result && !result.refused && result.answer != null && (
        <div className="rounded-lg border border-border bg-card p-4">
          <AnswerText answer={result.answer} sourceCount={result.sources.length} onCite={cite} />
          <p className="mt-2 text-xs text-muted-foreground">
            {t("Answered by {model} from {n} sources", {
              model: result.model,
              n: result.sources.length,
            })}
          </p>
        </div>
      )}
      {result && result.sources.length > 0 && (
        <div>
          <p className="text-xs font-medium text-muted-foreground">
            {t("Sources ({n})", { n: result.sources.length })}
          </p>
          <div className="mt-2 space-y-2">
            {result.sources.map((s) => (
              <HitCard
                key={s.chunk_id}
                ref={(el) => {
                  if (el) refs.current.set(s.n, el);
                }}
                hit={s}
                marker={s.n}
                highlighted={focused === s.n}
                expanded={focused === s.n}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function AskPanel({
  collection,
  rerankModel,
  chatOptions,
}: {
  collection: string;
  rerankModel: string;
  chatOptions: ModelPickerOption[];
}) {
  const { t } = useI18n();
  const [model, setModel] = useState("");
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const chosen = model || chatOptions[0]?.value || "";

  async function ask() {
    const q = question.trim();
    if (!q || !chosen) return;
    setBusy(true);
    setQuestion("");
    try {
      const result = await askCollection(collection, q, chosen, { rerankModel });
      setTurns((prev) => [...prev, { question: q, result, error: null }]);
    } catch (e) {
      const error = e instanceof Error ? e.message : String(e);
      setTurns((prev) => [...prev, { question: q, result: null, error }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <Field label="Answer model" htmlFor="ask-model" className="max-w-sm">
        <Select id="ask-model" value={chosen} onChange={(e) => setModel(e.target.value)}>
          {chatOptions.length === 0 && <option value="">No chat deployment available</option>}
          {chatOptions.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </Select>
      </Field>
      {turns.length === 0 ? (
        <EmptyState
          icon={<MessageSquareText className="h-5 w-5" />}
          title="Ask a question about these documents"
          description="Answers cite the passages they come from. If nothing relevant is found, no answer is given."
        />
      ) : (
        <div className="space-y-6">
          {turns.map((turn, i) => (
            <TurnView key={i} turn={turn} />
          ))}
        </div>
      )}
      <form
        className="flex items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          void ask();
        }}
      >
        <TextArea
          rows={2}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void ask();
            }
          }}
          placeholder="Ask a question..."
          aria-label="Question"
        />
        <Button type="submit" loading={busy} disabled={!question.trim() || !chosen}>
          <Send className="h-4 w-4" />
          {t("Ask")}
        </Button>
      </form>
    </div>
  );
}
