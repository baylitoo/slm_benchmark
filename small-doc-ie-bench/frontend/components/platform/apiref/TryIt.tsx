"use client";

import { useEffect, useRef, useState } from "react";
import { Play, Square } from "lucide-react";
import { Alert, Badge, Button, Field, TextArea, TextInput } from "../../ui";
import { useI18n } from "@/lib/i18n";
import { useHasApiKey } from "@/lib/apiKey";
import {
  buildTryRequest,
  prettyBody,
  sendTryRequest,
  type ApiOperation,
  type FormFieldSpec,
  type TryInputs,
  type TryResult,
} from "@/lib/api/openapi";

export function TryIt({
  op,
  fields,
  inputs,
  onChange,
}: {
  op: ApiOperation;
  fields: FormFieldSpec[];
  inputs: TryInputs;
  onChange: (next: TryInputs) => void;
}) {
  const { t } = useI18n();
  const hasKey = useHasApiKey();
  const [result, setResult] = useState<TryResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  const pathParams = op.parameters.filter((p) => p.in === "path");
  const queryParams = op.parameters.filter((p) => p.in === "query");
  const isForm = fields.length > 0;
  const isJson = Boolean(op.bodyType) && !isForm;

  async function send() {
    setError(null);
    setResult(null);
    let req;
    try {
      req = buildTryRequest(op, inputs);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    const controller = new AbortController();
    abort.current = controller;
    setSending(true);
    try {
      const final = await sendTryRequest(req, setResult, controller.signal);
      setResult(final);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : t("Network error"));
    } finally {
      setSending(false);
      abort.current = null;
    }
  }

  return (
    <div className="space-y-3">
      {!hasKey && (
        <Alert tone="warn">Requests are sent without an API key; set one from the key icon in the top bar.</Alert>
      )}
      {pathParams.length + queryParams.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2">
          {[...pathParams, ...queryParams].map((p) => {
            const bucket = p.in === "path" ? "pathParams" : "query";
            const id = `tryit-${p.in}-${p.name}`;
            return (
              <Field key={id} label={p.name} htmlFor={id} required={p.required} hint={p.in === "path" ? "Path parameter" : "Query parameter"}>
                <TextInput
                  id={id}
                  className="h-9 font-mono text-xs"
                  value={inputs[bucket][p.name] ?? ""}
                  onChange={(e) => onChange({ ...inputs, [bucket]: { ...inputs[bucket], [p.name]: e.target.value } })}
                />
              </Field>
            );
          })}
        </div>
      )}
      {isForm && (
        <div className="grid gap-3 sm:grid-cols-2">
          {fields.map((f) => {
            const id = `tryit-form-${f.name}`;
            return (
              <Field key={id} label={f.name} htmlFor={id} required={f.required}>
                {f.file ? (
                  <input
                    id={id}
                    type="file"
                    multiple={f.multiple}
                    onChange={(e) =>
                      onChange({ ...inputs, files: { ...inputs.files, [f.name]: Array.from(e.target.files ?? []) } })
                    }
                    className="block w-full text-xs text-muted-foreground file:mr-3 file:rounded-md file:border file:border-border file:bg-card file:px-3 file:py-1.5 file:text-xs file:text-foreground"
                  />
                ) : (
                  <TextInput
                    id={id}
                    className="h-9 font-mono text-xs"
                    placeholder={f.type}
                    value={inputs.form[f.name] ?? ""}
                    onChange={(e) => onChange({ ...inputs, form: { ...inputs.form, [f.name]: e.target.value } })}
                  />
                )}
              </Field>
            );
          })}
        </div>
      )}
      {isJson && (
        <Field label="Request body (JSON)" htmlFor="tryit-body">
          <TextArea
            id="tryit-body"
            rows={Math.min(16, Math.max(4, inputs.bodyText.split("\n").length + 1))}
            spellCheck={false}
            className="font-mono text-xs"
            value={inputs.bodyText}
            onChange={(e) => onChange({ ...inputs, bodyText: e.target.value })}
          />
        </Field>
      )}
      <div className="flex items-center gap-2">
        <Button type="button" size="sm" onClick={send} loading={sending}>
          {!sending && <Play className="h-3.5 w-3.5" />}
          Send request
        </Button>
        {sending && (
          <Button type="button" size="sm" variant="secondary" onClick={() => abort.current?.abort()}>
            <Square className="h-3.5 w-3.5" />
            Stop
          </Button>
        )}
      </div>
      {error && <Alert>{error}</Alert>}
      {result && (
        <div aria-live="polite">
          <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <Badge tone={result.status < 300 ? "ok" : result.status < 500 ? "warn" : "err"}>
              {`${result.status} ${result.statusText}`.trim()}
            </Badge>
            <span className="tabular-nums">{result.latencyMs} ms</span>
            {result.streaming && <Badge tone="info">{sending ? t("Streaming…") : t("Stream complete")}</Badge>}
            {result.contentType && <code className="font-mono text-[11px]">{result.contentType.split(";")[0]}</code>}
          </div>
          <pre
            aria-label={t("Response body")}
            className="max-h-[28rem] overflow-auto rounded-md border border-border bg-muted/40 p-3 font-mono text-[12px] leading-relaxed text-foreground"
          >
            {result.streaming ? result.text : prettyBody(result.text) || t("(empty body)")}
          </pre>
        </div>
      )}
    </div>
  );
}
