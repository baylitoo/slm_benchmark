"use client";

import { useState } from "react";
import { ArrowDown, ArrowUp, Trash2 } from "lucide-react";
import type { StepKindInfo, StepParamInfo, WorkflowStep } from "@/lib/api/workflows";
import { useI18n } from "@/lib/i18n";
import { Badge, Checkbox, Field, IconButton, Select, TextArea, TextInput } from "../../ui";
import { stepOutputRef } from "./model";

/** Comma-separated list; keeps the raw text so a trailing comma survives typing. */
function ListInput({
  id,
  value,
  onChange,
}: {
  id: string;
  value: unknown;
  onChange: (value: string[]) => void;
}) {
  const [text, setText] = useState(Array.isArray(value) ? value.join(", ") : "");
  return (
    <TextInput
      id={id}
      placeholder="comma, separated"
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        onChange(
          e.target.value
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
        );
      }}
    />
  );
}

function ParamInput({
  param,
  value,
  onChange,
  id,
}: {
  param: StepParamInfo;
  value: unknown;
  onChange: (value: unknown) => void;
  id: string;
}) {
  const { t } = useI18n();
  switch (param.type) {
    case "boolean":
      return (
        <Checkbox
          id={id}
          label={t(param.help || param.name)}
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
        />
      );
    case "integer":
      return (
        <TextInput
          id={id}
          type="number"
          value={value === undefined || value === null ? "" : String(value)}
          onChange={(e) => onChange(e.target.value === "" ? "" : Number(e.target.value))}
        />
      );
    case "select":
      return (
        <Select id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)}>
          {param.options.map((o) => (
            <option key={o} value={o}>
              {o}
            </option>
          ))}
        </Select>
      );
    case "string_list":
      return <ListInput key={id} id={id} value={value} onChange={onChange} />;
    case "text":
      return (
        <TextArea
          id={id}
          rows={3}
          className="font-mono text-xs"
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
        />
      );
    default:
      return (
        <TextInput
          id={id}
          className={param.type === "template" ? "font-mono text-xs" : undefined}
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
        />
      );
  }
}

export function StepCard({
  step,
  index,
  count,
  info,
  earlierIds,
  onChange,
  onMove,
  onRemove,
}: {
  step: WorkflowStep;
  index: number;
  count: number;
  info: StepKindInfo | undefined;
  earlierIds: string[];
  onChange: (step: WorkflowStep) => void;
  onMove: (delta: -1 | 1) => void;
  onRemove: () => void;
}) {
  const { t } = useI18n();
  const setParam = (name: string, value: unknown) =>
    onChange({ ...step, params: { ...step.params, [name]: value } });

  return (
    <li className="rounded-lg border border-border bg-card" data-testid={`step-${step.id}`}>
      <div className="flex flex-wrap items-center gap-3 border-b border-border px-4 py-3">
        <span className="grid h-6 w-6 place-items-center rounded-full bg-muted text-xs tabular-nums text-muted-foreground">
          {index + 1}
        </span>
        <span className="text-sm font-medium text-foreground">{t(info?.label ?? step.kind)}</span>
        <Badge>{step.kind}</Badge>
        <TextInput
          aria-label="Step id"
          className="h-8 w-40 font-mono text-xs"
          value={step.id}
          onChange={(e) => onChange({ ...step, id: e.target.value })}
        />
        <div className="ml-auto flex items-center gap-1.5">
          <IconButton label="Move up" disabled={index === 0} onClick={() => onMove(-1)}>
            <ArrowUp className="h-4 w-4" />
          </IconButton>
          <IconButton label="Move down" disabled={index === count - 1} onClick={() => onMove(1)}>
            <ArrowDown className="h-4 w-4" />
          </IconButton>
          <IconButton label="Remove step" onClick={onRemove}>
            <Trash2 className="h-4 w-4" />
          </IconButton>
        </div>
      </div>
      <div className="grid gap-4 px-4 py-4 sm:grid-cols-2">
        {info?.description && (
          <p className="text-xs text-muted-foreground sm:col-span-2">{t(info.description)}</p>
        )}
        {(info?.params ?? []).map((param) => {
          const id = `${step.id}-${param.name}`;
          const templated = param.type === "template" || param.type === "text";
          return (
            <Field
              key={param.name}
              label={param.name}
              htmlFor={id}
              required={param.required}
              hint={param.type === "boolean" ? undefined : param.help}
              className={param.type === "text" ? "sm:col-span-2" : undefined}
            >
              <ParamInput
                id={id}
                param={param}
                value={step.params[param.name]}
                onChange={(v) => setParam(param.name, v)}
              />
              {templated && earlierIds.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {earlierIds.map((earlier) => (
                    <button
                      key={earlier}
                      type="button"
                      onClick={() =>
                        setParam(param.name, `${String(step.params[param.name] ?? "")}${stepOutputRef(earlier)}`)
                      }
                      title={t("Insert this step's output")}
                      className="rounded border border-border bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground transition hover:border-accent hover:text-accent"
                    >
                      {stepOutputRef(earlier)}
                    </button>
                  ))}
                </div>
              )}
            </Field>
          );
        })}
      </div>
    </li>
  );
}
