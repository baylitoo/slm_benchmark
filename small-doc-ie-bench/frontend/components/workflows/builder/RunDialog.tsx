"use client";

import { useState } from "react";
import { useI18n } from "@/lib/i18n";
import { Alert, Button, Checkbox, Dialog, Field, TextArea, TextInput } from "../../ui";
import type { InputField } from "./graph";

export type RunMode = "test" | "run";

/** A file as the executor's document steps take it. */
export interface FileInputValue {
  filename: string;
  content_b64: string;
}

/** Files travel base64-encoded inside the run request, which the API caps (26 MB by default). */
export const MAX_FILE_BYTES = 18 * 1024 * 1024;

export function readFileInput(file: File): Promise<FileInputValue> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error("could not read the file"));
    reader.onload = () => {
      const url = String(reader.result ?? "");
      resolve({ filename: file.name, content_b64: url.slice(url.indexOf(",") + 1) });
    };
    reader.readAsDataURL(file);
  });
}

type Draft = Record<string, unknown>;

/** The form a run starts from, generated from the inputs declared on Start. */
export function RunDialog({
  open,
  mode,
  fields,
  initial,
  simulated,
  blocked,
  busy,
  error,
  onClose,
  onStart,
}: {
  open: boolean;
  mode: RunMode;
  fields: InputField[];
  /** Values of the previous run, so a second test does not start from scratch. */
  initial: Draft;
  /** Test only: steps that will be simulated, and steps skipped because of them. */
  simulated: string[];
  blocked: string[];
  busy: boolean;
  error: string | null;
  onClose: () => void;
  onStart: (input: Record<string, unknown>) => void;
}) {
  const { t } = useI18n();
  const [values, setValues] = useState<Draft>(initial);
  const [raw, setRaw] = useState("{}");
  const [problem, setProblem] = useState<string | null>(null);
  const set = (name: string, value: unknown) => setValues((v) => ({ ...v, [name]: value }));

  function submit() {
    const input: Record<string, unknown> = {};
    if (fields.length === 0) {
      try {
        const parsed: unknown = JSON.parse(raw || "{}");
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) throw new Error();
        Object.assign(input, parsed);
      } catch {
        setProblem(t("The input must be a JSON object."));
        return;
      }
    }
    for (const field of fields) {
      let value = values[field.name];
      if (field.type === "json" && typeof value === "string") {
        if (value.trim() === "") value = undefined;
        else {
          try {
            value = JSON.parse(value);
          } catch {
            setProblem(t("“{name}” is not valid JSON.", { name: field.name }));
            return;
          }
        }
      }
      if (field.type === "boolean") value = value === true;
      const empty = value === undefined || value === null || value === "";
      if (empty && field.required) {
        setProblem(t("“{name}” is required.", { name: field.name }));
        return;
      }
      if (!empty) input[field.name] = value;
    }
    setProblem(null);
    onStart(input);
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={mode === "test" ? "Test this workflow" : "Run this workflow"}
      subtitle={
        mode === "test"
          ? "Runs the workflow as it is on the canvas, saved or not."
          : "Runs the saved version."
      }
      className="max-w-lg"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={submit} loading={busy}>
            {mode === "test" ? "Start test" : "Start run"}
          </Button>
        </>
      }
    >
      <div className="scroll-thin max-h-[60vh] space-y-3 overflow-y-auto pr-1">
        {mode === "test" && simulated.length > 0 && (
          <Alert tone="warn">
            {t("Dry run: {steps} will not be executed, because they write outside the platform.", {
              steps: simulated.join(", "),
            })}
            {blocked.length > 0 &&
              ` ${t("Skipped as a result: {steps}.", { steps: blocked.join(", ") })}`}
          </Alert>
        )}
        {fields.length === 0 && (
          <Field
            label="Input (JSON)"
            hint="No input is declared on Start. Send a raw JSON object if the steps expect one."
            htmlFor="run-raw-input"
          >
            <TextArea
              id="run-raw-input"
              rows={4}
              value={raw}
              spellCheck={false}
              onChange={(e) => setRaw(e.target.value)}
              className="font-mono text-xs"
            />
          </Field>
        )}
        {fields.map((field) => {
          const id = `run-input-${field.name}`;
          const value = values[field.name];
          if (field.type === "boolean") {
            return (
              <Checkbox
                key={field.name}
                label={field.name}
                hint={field.description}
                checked={value === true}
                onChange={(e) => set(field.name, e.target.checked)}
              />
            );
          }
          return (
            <Field
              key={field.name}
              label={field.name}
              hint={field.description}
              htmlFor={id}
              required={field.required}
            >
              {field.type === "file" ? (
                <>
                  <input
                    id={id}
                    type="file"
                    className="block w-full text-xs text-foreground file:mr-3 file:rounded file:border file:border-border file:bg-card file:px-2.5 file:py-1.5 file:text-xs file:text-foreground"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return set(field.name, undefined);
                      if (file.size > MAX_FILE_BYTES) {
                        e.target.value = "";
                        set(field.name, undefined);
                        return setProblem(
                          t("“{name}” is too large: a run takes files up to {limit} MB.", {
                            name: file.name,
                            limit: MAX_FILE_BYTES / 1024 / 1024,
                          }),
                        );
                      }
                      setProblem(null);
                      readFileInput(file).then(
                        (loaded) => set(field.name, loaded),
                        () => setProblem(t("“{name}” could not be read.", { name: file.name })),
                      );
                    }}
                  />
                  {typeof value === "object" && value !== null && "filename" in value && (
                    <p className="mt-1 font-mono text-xs text-muted-foreground">
                      {String((value as FileInputValue).filename)}
                    </p>
                  )}
                </>
              ) : field.type === "number" ? (
                <TextInput
                  id={id}
                  type="number"
                  value={typeof value === "number" ? value : ""}
                  onChange={(e) =>
                    set(field.name, e.target.value === "" ? undefined : Number(e.target.value))
                  }
                  className="h-9 text-xs"
                />
              ) : (
                <TextArea
                  id={id}
                  rows={field.type === "json" ? 4 : 2}
                  spellCheck={false}
                  value={
                    typeof value === "string"
                      ? value
                      : value === undefined
                        ? ""
                        : JSON.stringify(value, null, 2)
                  }
                  onChange={(e) => set(field.name, e.target.value)}
                  className={field.type === "json" ? "font-mono text-xs" : "text-xs"}
                />
              )}
            </Field>
          );
        })}
        {(problem || error) && <Alert tone="err">{problem ?? error}</Alert>}
      </div>
    </Dialog>
  );
}
