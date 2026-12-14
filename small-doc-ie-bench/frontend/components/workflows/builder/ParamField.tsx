"use client";

import { Code2 } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { StepParamInfo } from "@/lib/api/workflows";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { Checkbox, Field, Select, TextArea, TextInput } from "../../ui";
import { insertAt, type RefIssue, type VariableOption } from "./graph";

export type PickerOptions = Partial<Record<NonNullable<StepParamInfo["picker"]>, string[]>>;

const REF_MESSAGES: Record<RefIssue["reason"], string> = {
  self: "“{ref}” is this step: a step cannot read its own output.",
  unknown: "“{ref}” is not a step of this workflow.",
  not_upstream: "“{ref}” does not run before this step. Add it under “Runs after” to read it.",
};

/** Inline warnings for references a field cannot resolve. */
export function RefWarnings({ issues }: { issues: RefIssue[] }) {
  const { t } = useI18n();
  if (issues.length === 0) return null;
  return (
    <ul className="mt-1 space-y-0.5">
      {issues.map((issue) => (
        <li
          key={`${issue.reason}:${issue.ref}`}
          role="alert"
          className="text-xs text-red-700 dark:text-red-400"
        >
          {t(REF_MESSAGES[issue.reason], { ref: issue.ref })}
        </li>
      ))}
    </ul>
  );
}

/** "Insert variable": the workflow inputs and every upstream step's output fields. */
export function VariablePicker({
  options,
  onPick,
}: {
  options: VariableOption[];
  onPick: (value: string) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onDown(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setOpen(false);
    }
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out: { group: string; items: VariableOption[] }[] = [];
    for (const option of options) {
      if (q && !option.value.toLowerCase().includes(q)) continue;
      const last = out[out.length - 1];
      if (last && last.group === option.group) last.items.push(option);
      else out.push({ group: option.group, items: [option] });
    }
    return out;
  }, [options, query]);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        onMouseDown={(e) => e.preventDefault()}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1 rounded px-1 py-0.5 text-[11px] font-medium text-accent transition hover:bg-accent/10"
      >
        <Code2 className="h-3 w-3" />
        {t("Insert variable")}
      </button>
      {open && (
        <div
          role="dialog"
          aria-label={t("Insert variable")}
          className="absolute right-0 top-full z-30 mt-1 flex max-h-72 w-72 flex-col rounded border border-border bg-card shadow-elevated"
        >
          <div className="border-b border-border p-1.5">
            <TextInput
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search variables"
              aria-label="Search variables"
              className="h-7 text-xs"
            />
          </div>
          <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-1">
            {groups.length === 0 && (
              <p className="px-2 py-3 text-xs text-muted-foreground">
                {t("Nothing to insert yet: declare an input on Start or add a step before this one.")}
              </p>
            )}
            {groups.map(({ group, items }) => (
              <div key={group}>
                <p className="px-2 pb-0.5 pt-2 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  {group === "input" ? t("Workflow input") : group}
                </p>
                {items.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    title={option.description ? t(option.description) : undefined}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      onPick(option.value);
                      setOpen(false);
                      setQuery("");
                    }}
                    className="flex w-full items-center justify-between gap-2 rounded px-2 py-1 text-left transition hover:bg-muted"
                  >
                    <span className="truncate font-mono text-[11px] text-foreground">
                      {option.value}
                    </span>
                    <span className="shrink-0 text-[10px] text-muted-foreground">
                      {option.type}
                    </span>
                  </button>
                ))}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * A text field that takes `{{...}}` templates: a label row with the variable
 * picker, a mono input or textarea, and warnings for unusable references.
 */
export function TemplateField({
  label,
  hint,
  value,
  onChange,
  variables,
  issues = [],
  required,
  multiline,
  rows = 2,
  placeholder,
  focusKey,
  invalid,
}: {
  label: string;
  hint?: string;
  value: string;
  onChange: (next: string) => void;
  variables: VariableOption[];
  issues?: RefIssue[];
  required?: boolean;
  multiline?: boolean;
  rows?: number;
  placeholder?: string;
  /** Changes when the field should take focus (click on an edge label, a problem). */
  focusKey?: string | number | null;
  invalid?: boolean;
}) {
  const { t } = useI18n();
  const id = useId();
  const ref = useRef<HTMLTextAreaElement & HTMLInputElement>(null);
  const caret = useRef<number | null>(null);

  useEffect(() => {
    if (focusKey !== null && focusKey !== undefined) ref.current?.focus();
  }, [focusKey]);

  useEffect(() => {
    if (caret.current !== null && ref.current) {
      ref.current.setSelectionRange(caret.current, caret.current);
      caret.current = null;
    }
  }, [value]);

  function insert(variable: string) {
    const el = ref.current;
    const focused = el !== null && document.activeElement === el;
    const next = insertAt(
      value,
      variable,
      focused ? el.selectionStart : null,
      focused ? el.selectionEnd : null,
    );
    caret.current = next.caret;
    onChange(next.text);
    el?.focus();
  }

  const className = cn(
    "font-mono text-xs",
    (invalid || issues.length > 0) && "border-red-600/60",
  );
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label htmlFor={id} className="flex items-center gap-1 text-xs font-medium text-foreground">
          {t(label)}
          {required && <span className="text-red-600">*</span>}
        </label>
        <VariablePicker options={variables} onPick={insert} />
      </div>
      {multiline ? (
        <TextArea
          id={id}
          ref={ref}
          rows={rows}
          spellCheck={false}
          value={value}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)}
          className={className}
        />
      ) : (
        <TextInput
          id={id}
          ref={ref}
          spellCheck={false}
          value={value}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)}
          className={cn(className, "h-9")}
        />
      )}
      {hint && <p className="mt-1 text-xs text-muted-foreground">{t(hint)}</p>}
      <RefWarnings issues={issues} />
    </div>
  );
}

function ListInput({
  id,
  value,
  onChange,
}: {
  id: string;
  value: string[];
  onChange: (next: string[]) => void;
}) {
  // The raw text is kept while typing so a trailing comma is not swallowed.
  const [raw, setRaw] = useState(value.join(", "));
  const last = useRef(value);
  useEffect(() => {
    if (JSON.stringify(last.current) !== JSON.stringify(value)) setRaw(value.join(", "));
    last.current = value;
  }, [value]);
  return (
    <TextInput
      id={id}
      value={raw}
      className="h-9 text-xs"
      placeholder="one, two, three"
      onChange={(e) => {
        setRaw(e.target.value);
        const next = e.target.value
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        last.current = next;
        onChange(next);
      }}
    />
  );
}

/** The control for one catalog param, chosen from its type and picker hint. */
export function ParamField({
  param,
  value,
  onChange,
  variables,
  issues,
  pickers,
  missing,
  focusKey,
}: {
  param: StepParamInfo;
  value: unknown;
  onChange: (next: unknown) => void;
  variables: VariableOption[];
  issues: RefIssue[];
  pickers: PickerOptions;
  missing?: boolean;
  focusKey?: string | number | null;
}) {
  const id = useId();
  const listId = useId();

  if (param.type === "boolean") {
    return (
      <Checkbox
        label={param.name}
        hint={param.help || undefined}
        checked={value === true}
        onChange={(e) => onChange(e.target.checked)}
      />
    );
  }
  if (param.type === "text" || param.type === "template") {
    return (
      <TemplateField
        label={param.name}
        hint={param.help || undefined}
        value={typeof value === "string" ? value : value == null ? "" : JSON.stringify(value)}
        onChange={onChange}
        variables={variables}
        issues={issues}
        required={param.required}
        multiline
        rows={param.type === "text" ? 5 : 2}
        invalid={missing}
        focusKey={focusKey}
      />
    );
  }
  if (param.type === "string" && !param.picker) {
    return (
      <TemplateField
        label={param.name}
        hint={param.help || undefined}
        value={typeof value === "string" ? value : ""}
        onChange={onChange}
        variables={variables}
        issues={issues}
        required={param.required}
        invalid={missing}
        focusKey={focusKey}
      />
    );
  }

  const options = param.picker ? (pickers[param.picker] ?? []) : [];
  return (
    <Field label={param.name} hint={param.help || undefined} htmlFor={id} required={param.required}>
      {param.type === "select" ? (
        <Select
          id={id}
          value={typeof value === "string" ? value : ""}
          onChange={(e) => onChange(e.target.value)}
          className="h-9 text-xs"
        >
          {!param.options.includes(String(value ?? "")) && <option value="">—</option>}
          {param.options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </Select>
      ) : param.type === "integer" ? (
        <TextInput
          id={id}
          type="number"
          step={1}
          value={typeof value === "number" ? value : ""}
          onChange={(e) =>
            onChange(e.target.value === "" ? null : Math.trunc(Number(e.target.value)))
          }
          className="h-9 text-xs"
        />
      ) : param.type === "string_list" ? (
        <ListInput
          id={id}
          value={Array.isArray(value) ? (value as string[]) : []}
          onChange={onChange}
        />
      ) : (
        <>
          <TextInput
            id={id}
            list={listId}
            value={typeof value === "string" ? value : ""}
            onChange={(e) => onChange(e.target.value)}
            autoComplete="off"
            className={cn("h-9 font-mono text-xs", missing && "border-red-600/60")}
          />
          <datalist id={listId}>
            {options.map((option) => (
              <option key={option} value={option} />
            ))}
          </datalist>
        </>
      )}
    </Field>
  );
}
