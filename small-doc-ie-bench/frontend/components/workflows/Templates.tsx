"use client";

import { useMemo, useState } from "react";
import { ArrowRight, Boxes, Cpu, LayoutTemplate } from "lucide-react";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { useAsync } from "@/lib/useAsync";
import { ApiUnavailable } from "@/lib/api/core";
import type { DynamicFieldSpec } from "@/lib/api/schemas";
import {
  getWorkflowTemplate,
  installWorkflowTemplate,
  listWorkflowTemplates,
  type TemplateIndustry,
  type TemplateInstallResult,
  type WorkflowTemplateSummary,
} from "@/lib/api/workflow_templates";
import {
  Alert,
  Badge,
  Button,
  ComingSoon,
  EmptyState,
  Field,
  Sheet,
  Skeleton,
  TextInput,
} from "../ui";
import { PageHeader } from "../patterns/PageHeader";
import { Toolbar } from "../patterns/Toolbar";
import { ResultLine } from "../patterns/ResultLine";

export const INDUSTRY_LABELS: Record<TemplateIndustry, string> = {
  finance: "Finance",
  procurement: "Procurement",
  logistics: "Logistics",
  banking: "Banking & KYC",
  legal: "Legal",
  hr: "HR",
  support: "Customer support",
  privacy: "Privacy & GDPR",
  insurance: "Insurance",
  productivity: "Productivity",
};

const STEP_LABELS: Record<string, string> = {
  parse: "Parse",
  chunk: "Chunk",
  embed: "Embed",
  extract: "Extract",
  pii_detect: "Detect PII",
  anonymize: "Anonymize",
  guardrails: "Guardrails",
  chat: "Chat",
  agent: "Agent",
  http: "Webhook",
};

const NAME_RE = /^[a-z][a-z0-9-]{0,62}$/;

function matches(template: WorkflowTemplateSummary, query: string): boolean {
  if (!query) return true;
  return [template.title, template.summary, template.id, ...template.schema_names]
    .join(" ")
    .toLowerCase()
    .includes(query.toLowerCase());
}

export function Templates({ active: _active }: { active: boolean }) {
  const { t } = useI18n();
  const list = useAsync("workflow-templates", listWorkflowTemplates);
  const [industry, setIndustry] = useState<TemplateIndustry | "">("");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const all = useMemo(() => list.data ?? [], [list.data]);
  const industries = useMemo(
    () =>
      (Object.keys(INDUSTRY_LABELS) as TemplateIndustry[]).filter((id) =>
        all.some((x) => x.industry === id),
      ),
    [all],
  );
  const shown = all.filter(
    (x) => (!industry || x.industry === industry) && matches(x, query.trim()),
  );

  return (
    <div>
      <PageHeader
        title="Templates"
        subtitle="Ready-made workflows by use case. Open one to see its steps, schema and sample output, then install it in one click."
      />
      <Toolbar
        onReset={() => {
          setIndustry("");
          setQuery("");
        }}
        resetDisabled={!industry && !query}
      >
        <TextInput
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search templates"
          aria-label="Search templates"
          className="h-8 w-56"
        />
        <div className="flex flex-wrap gap-1.5" role="group" aria-label={t("Industry")}>
          {industries.map((id) => (
            <button
              key={id}
              type="button"
              aria-pressed={industry === id}
              onClick={() => setIndustry(industry === id ? "" : id)}
              className={cn(
                "rounded-full border px-2.5 py-1 text-xs font-medium transition",
                industry === id
                  ? "border-accent bg-accent/10 text-accent"
                  : "border-border bg-card text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              {t(INDUSTRY_LABELS[id])}
            </button>
          ))}
        </div>
      </Toolbar>

      {list.error ? (
        <ComingSoon error={list.error} />
      ) : list.loading && !list.data ? (
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-40" />
          ))}
        </div>
      ) : shown.length === 0 ? (
        <EmptyState
          icon={<LayoutTemplate className="h-5 w-5" />}
          title="No templates match"
          description="Try another industry or clear the search."
        />
      ) : (
        <>
          <ResultLine shown={shown.length} total={all.length} noun="templates" />
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {shown.map((template) => (
              <TemplateCard
                key={template.id}
                template={template}
                onOpen={() => setSelected(template.id)}
              />
            ))}
          </div>
        </>
      )}

      <Sheet open={selected !== null} onClose={() => setSelected(null)}>
        {selected && <TemplateDetail key={selected} id={selected} />}
      </Sheet>
    </div>
  );
}

function TemplateCard({
  template,
  onOpen,
}: {
  template: WorkflowTemplateSummary;
  onOpen: () => void;
}) {
  const { t } = useI18n();
  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex h-full flex-col rounded-lg border border-border bg-card p-4 text-left shadow-card transition hover:border-accent/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
    >
      <div className="mb-2 flex items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">{t(template.title)}</h3>
        <Badge>{t(INDUSTRY_LABELS[template.industry] ?? template.industry)}</Badge>
      </div>
      <p className="mb-3 flex-1 text-xs text-muted-foreground">{t(template.summary)}</p>
      <div className="flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
        {template.step_kinds.map((kind, index) => (
          <span key={index} className="inline-flex items-center gap-1">
            {index > 0 && <ArrowRight className="h-3 w-3" />}
            <span className="rounded border border-border px-1.5 py-0.5">
              {t(STEP_LABELS[kind] ?? kind)}
            </span>
          </span>
        ))}
      </div>
    </button>
  );
}

function SectionTitle({ children }: { children: string }) {
  const { t } = useI18n();
  return (
    <h4 className="mb-2 mt-5 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
      {t(children)}
    </h4>
  );
}

function FieldList({ fields, depth = 0 }: { fields: DynamicFieldSpec[]; depth?: number }) {
  return (
    <ul className={cn("space-y-1", depth > 0 && "ml-4 mt-1 border-l border-border pl-3")}>
      {fields.map((field) => (
        <li key={field.name} className="text-xs">
          <span className="font-mono text-foreground">{field.name}</span>{" "}
          <span className="text-muted-foreground">{field.type}</span>
          {field.description && (
            <span className="text-muted-foreground"> · {field.description}</span>
          )}
          {field.fields && field.fields.length > 0 && (
            <FieldList fields={field.fields} depth={depth + 1} />
          )}
        </li>
      ))}
    </ul>
  );
}

function TemplateDetail({ id }: { id: string }) {
  const { t } = useI18n();
  const detail = useAsync(`workflow-template:${id}`, () => getWorkflowTemplate(id));
  const [name, setName] = useState(id);
  const [installing, setInstalling] = useState(false);
  const [result, setResult] = useState<TemplateInstallResult | null>(null);
  const [error, setError] = useState<unknown>(null);

  const template = detail.data;
  if (detail.error) return <ComingSoon error={detail.error} />;
  if (!template) return <Skeleton className="h-64" />;

  async function install() {
    setInstalling(true);
    setError(null);
    setResult(null);
    try {
      setResult(await installWorkflowTemplate(id, name === id ? undefined : name));
    } catch (e) {
      setError(e);
    } finally {
      setInstalling(false);
    }
  }

  return (
    <div>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-foreground">{t(template.title)}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{t(template.description)}</p>
        </div>
        <Badge>{t(INDUSTRY_LABELS[template.industry] ?? template.industry)}</Badge>
      </div>

      <SectionTitle>Inputs</SectionTitle>
      <ul className="space-y-1">
        {template.inputs.map((input) => (
          <li key={input.name} className="text-xs">
            <span className="font-mono text-foreground">{input.name}</span>{" "}
            <span className="text-muted-foreground">· {t(input.description)}</span>
          </li>
        ))}
      </ul>

      <SectionTitle>Steps</SectionTitle>
      <ol className="space-y-1.5">
        {template.workflow.steps.map((step, index) => {
          const model = step.params.model_profile ?? step.params.model;
          return (
            <li key={step.id} className="flex items-center gap-2 text-sm">
              <span className="grid h-5 w-5 shrink-0 place-items-center rounded-full border border-border text-[11px] tabular-nums text-muted-foreground">
                {index + 1}
              </span>
              <span className="font-mono text-foreground">{step.id}</span>
              <Badge tone="info">{t(STEP_LABELS[step.kind] ?? step.kind)}</Badge>
              {typeof model === "string" && (
                <span className="font-mono text-xs text-muted-foreground">{model}</span>
              )}
            </li>
          );
        })}
      </ol>

      {template.schemas.map((schema) => (
        <div key={schema.document_type}>
          <SectionTitle>Schema</SectionTitle>
          <p className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-foreground">
            <Boxes className="h-3.5 w-3.5 text-muted-foreground" />
            {schema.document_type}
          </p>
          <FieldList fields={schema.fields} />
        </div>
      ))}

      <SectionTitle>Sample output</SectionTitle>
      <pre className="scroll-thin max-h-72 overflow-auto rounded-md border border-border bg-muted/40 p-3 text-[11px] leading-relaxed text-foreground">
        {JSON.stringify(template.sample_output, null, 2)}
      </pre>

      <SectionTitle>Recommended models</SectionTitle>
      <ul className="space-y-1.5">
        {template.recommended_models.map((model) => (
          <li key={model.model} className="flex items-start gap-2 text-xs">
            <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground" />
            <span>
              <span className="font-medium text-foreground">{model.label}</span>{" "}
              <span className="font-mono text-muted-foreground">{model.model}</span>
              <span className="block text-muted-foreground">{t(model.role)}</span>
            </span>
          </li>
        ))}
      </ul>

      <div className="mt-6 rounded-lg border border-border bg-card p-4">
        <Field
          label="Workflow name"
          htmlFor="template-install-name"
          hint="Lowercase letters, digits and dashes. Schemas keep their own names."
        >
          <TextInput
            id="template-install-name"
            value={name}
            onChange={(e) => setName(e.target.value.trim())}
          />
        </Field>
        <div className="mt-3 flex justify-end">
          <Button onClick={install} loading={installing} disabled={!NAME_RE.test(name)}>
            Install template
          </Button>
        </div>
        {result && (
          <Alert tone="info" className="mt-3">
            {t("Installed as {name}. Schemas: {schemas}.", {
              name: result.workflow.name,
              schemas: result.schemas
                .map(
                  (s) =>
                    `${s.name} (${t(s.status === "created" ? "created" : "already registered")})`,
                )
                .join(", "),
            })}
          </Alert>
        )}
        {error instanceof ApiUnavailable && error.status === 501 ? (
          <Alert tone="warn" className="mt-3">
            Workflow definitions are not available on this server yet, so templates cannot be
            installed.
          </Alert>
        ) : error ? (
          <Alert className="mt-3">
            {error instanceof Error ? error.message : t("Install failed")}
          </Alert>
        ) : null}
      </div>
    </div>
  );
}
