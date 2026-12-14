"use client";

import { useState } from "react";
import { ChevronRight } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/cn";
import { fieldRows, typeLabel, type FieldRow, type OpenApiDoc, type SchemaObject } from "@/lib/api/openapi";

/** Readable field table for a schema; nested objects expand in place (resolved on demand). */
export function SchemaTable({ doc, schema }: { doc: OpenApiDoc; schema: SchemaObject | undefined }) {
  const { t } = useI18n();
  const rows = fieldRows(doc, schema);
  if (rows.length === 0) {
    const label = typeLabel(doc, schema);
    return (
      <p className="rounded-md border border-border bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
        {label === "any" || label === "object" ? t("Any JSON value.") : <code className="font-mono text-foreground">{label}</code>}
      </p>
    );
  }
  const label = typeLabel(doc, schema);
  return (
    <div className="overflow-x-auto rounded-md border border-border">
      {(label.includes("[]") || label.startsWith("map<")) && (
        <p className="border-b border-border px-3 py-1.5 text-[11px] text-muted-foreground">
          <code className="font-mono">{label}</code>
        </p>
      )}
      <table className="w-full text-left text-xs">
        <thead className="bg-muted/40 text-[11px] uppercase tracking-wide text-muted-foreground">
          <tr>
            <th className="px-3 py-2 font-medium">{t("Field")}</th>
            <th className="px-3 py-2 font-medium">{t("Type")}</th>
            <th className="px-3 py-2 font-medium">{t("Description")}</th>
          </tr>
        </thead>
        <tbody>
          <Rows doc={doc} rows={rows} depth={0} />
        </tbody>
      </table>
    </div>
  );
}

function Rows({ doc, rows, depth }: { doc: OpenApiDoc; rows: FieldRow[]; depth: number }) {
  return (
    <>
      {rows.map((row) => (
        <Row key={row.name} doc={doc} row={row} depth={depth} />
      ))}
    </>
  );
}

function Row({ doc, row, depth }: { doc: OpenApiDoc; row: FieldRow; depth: number }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const children = open && row.nested ? fieldRows(doc, row.nested.schema, row.nested.seen) : [];
  return (
    <>
      <tr className="border-t border-border align-top">
        <td className="whitespace-nowrap px-3 py-2" style={{ paddingLeft: `${0.75 + depth * 1}rem` }}>
          <span className="inline-flex items-center gap-1">
            {row.nested ? (
              <button
                type="button"
                onClick={() => setOpen((o) => !o)}
                aria-expanded={open}
                aria-label={t(open ? "Collapse {name}" : "Expand {name}", { name: row.name })}
                className="-ml-1 rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <ChevronRight className={cn("h-3.5 w-3.5 transition", open && "rotate-90")} />
              </button>
            ) : (
              depth > 0 && <span className="w-4" />
            )}
            <code className="font-mono text-foreground">{row.name}</code>
            {row.required && (
              <span className="text-[10px] font-medium text-rose-500" title={t("Required")}>
                *
              </span>
            )}
          </span>
        </td>
        <td className="px-3 py-2">
          <code className="break-all font-mono text-muted-foreground">{row.type}</code>
        </td>
        <td className="px-3 py-2 text-muted-foreground">
          {row.description && <span className="whitespace-pre-line">{row.description}</span>}
          {row.defaultValue !== undefined && (
            <span className="mt-0.5 block text-[11px]">
              {t("Default")}: <code className="font-mono">{row.defaultValue}</code>
            </span>
          )}
        </td>
      </tr>
      {children.length > 0 && <Rows doc={doc} rows={children} depth={depth + 1} />}
    </>
  );
}
