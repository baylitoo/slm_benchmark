"use client";

import { useMemo, useState } from "react";
import { KeyRound } from "lucide-react";
import { Badge, Card } from "../../ui";
import { useI18n } from "@/lib/i18n";
import { API_BASE } from "@/lib/env";
import {
  exampleBody,
  formFields,
  typeLabel,
  type ApiOperation,
  type JsonValue,
  type OpenApiDoc,
  type SnippetInput,
  type TryInputs,
} from "@/lib/api/openapi";
import { MethodBadge } from "./MethodBadge";
import { SchemaTable } from "./SchemaTable";
import { CodeSnippets } from "./CodeSnippets";
import { TryIt } from "./TryIt";

function initialInputs(doc: OpenApiDoc, op: ApiOperation): TryInputs {
  const example = exampleBody(doc, op);
  return {
    pathParams: {},
    query: {},
    bodyText: example === null ? "" : JSON.stringify(example, null, 2),
    form: {},
    files: {},
  };
}

function parsedBody(text: string, fallback: JsonValue | null): JsonValue | null {
  if (!text.trim()) return null;
  try {
    return JSON.parse(text) as JsonValue;
  } catch {
    return fallback;
  }
}

/** One operation: description, auth, parameters, body + response schemas, snippets and Try it. */
export function OperationDetail({ doc, op }: { doc: OpenApiDoc; op: ApiOperation }) {
  const { t } = useI18n();
  const [inputs, setInputs] = useState<TryInputs>(() => initialInputs(doc, op));
  const fields = useMemo(() => formFields(doc, op), [doc, op]);
  const example = useMemo(() => exampleBody(doc, op), [doc, op]);

  const snippetInput: SnippetInput = {
    op,
    baseUrl: API_BASE,
    pathParams: inputs.pathParams,
    query: inputs.query,
    body: parsedBody(inputs.bodyText, example),
    form: inputs.form,
    files: fields.filter((f) => f.file).map((f) => f.name),
  };

  const params = op.parameters;
  const success = op.responses.find((r) => r.status.startsWith("2"));

  return (
    <div className="min-w-0 space-y-4">
      <Card>
        <div className="flex flex-wrap items-center gap-2">
          <MethodBadge method={op.method} />
          <code className="break-all font-mono text-sm text-foreground">{op.path}</code>
          {op.deprecated && <Badge tone="warn">Deprecated</Badge>}
        </div>
        <h2 className="mt-3 text-base font-semibold text-foreground">{op.summary}</h2>
        {op.description && (
          <p className="mt-1 whitespace-pre-line text-sm text-muted-foreground">{op.description}</p>
        )}
        <div className="mt-4 flex items-start gap-2 rounded-md border border-border bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
          <KeyRound className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <p>
            {t("Authenticate with the")} <code className="font-mono text-foreground">X-API-Key</code>{" "}
            {t("header.")}
            {op.acceptsBearer && (
              <>
                {" "}
                {t("This endpoint also accepts")}{" "}
                <code className="font-mono text-foreground">Authorization: Bearer &lt;key&gt;</code>
                {t(", so stock OpenAI clients work unchanged.")}
              </>
            )}
          </p>
        </div>
      </Card>

      {params.length > 0 && (
        <Card title="Parameters">
          <div className="overflow-x-auto rounded-md border border-border">
            <table className="w-full text-left text-xs">
              <thead className="bg-muted/40 text-[11px] uppercase tracking-wide text-muted-foreground">
                <tr>
                  <th className="px-3 py-2 font-medium">{t("Name")}</th>
                  <th className="px-3 py-2 font-medium">{t("Location")}</th>
                  <th className="px-3 py-2 font-medium">{t("Type")}</th>
                  <th className="px-3 py-2 font-medium">{t("Description")}</th>
                </tr>
              </thead>
              <tbody>
                {params.map((p) => (
                  <tr key={`${p.in}:${p.name}`} className="border-t border-border align-top">
                    <td className="whitespace-nowrap px-3 py-2">
                      <code className="font-mono text-foreground">{p.name}</code>
                      {p.required && <span className="ml-1 text-[10px] text-rose-500">*</span>}
                    </td>
                    <td className="px-3 py-2 text-muted-foreground">{p.in}</td>
                    <td className="px-3 py-2">
                      <code className="font-mono text-muted-foreground">{typeLabel(doc, p.schema)}</code>
                    </td>
                    <td className="px-3 py-2 text-muted-foreground">{p.description ?? p.schema?.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {op.bodyType && (
        <Card
          title="Request body"
          actions={<code className="font-mono text-[11px] text-muted-foreground">{op.bodyType}</code>}
        >
          <SchemaTable doc={doc} schema={op.bodySchema} />
        </Card>
      )}

      <Card title="Response">
        {success ? (
          <>
            <p className="mb-2 text-xs text-muted-foreground">
              <Badge tone="ok" className="mr-2">
                {success.status}
              </Badge>
              {success.description}
            </p>
            <SchemaTable doc={doc} schema={success.schema} />
          </>
        ) : (
          <p className="text-xs text-muted-foreground">{t("No success response is documented.")}</p>
        )}
        {op.responses.filter((r) => r !== success).length > 0 && (
          <ul className="mt-3 space-y-1 text-xs text-muted-foreground">
            {op.responses
              .filter((r) => r !== success)
              .map((r) => (
                <li key={r.status} className="flex items-center gap-2">
                  <code className="font-mono text-foreground">{r.status}</code>
                  <span>{r.description}</span>
                </li>
              ))}
          </ul>
        )}
      </Card>

      <Card title="Examples">
        <CodeSnippets input={snippetInput} />
      </Card>

      <Card title="Try it" subtitle="Sends a live request to this server with your stored API key.">
        <TryIt op={op} fields={fields} inputs={inputs} onChange={setInputs} />
      </Card>
    </div>
  );
}
