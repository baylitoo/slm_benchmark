"use client";

import { useEffect, useState } from "react";
import { CalendarClock, Pencil, Play, Plus, Trash2 } from "lucide-react";
import {
  createWorkflowSchedule,
  deleteWorkflowSchedule,
  listWorkflowSchedules,
  previewWorkflowSchedule,
  triggerWorkflowSchedule,
  updateWorkflowSchedule,
  type SchedulePreview,
  type WorkflowSchedule,
} from "@/lib/api/workflow_schedules";
import { usePolling } from "@/lib/usePolling";
import { toUserMessage } from "@/lib/errors";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/cn";
import { useToast } from "../Toast";
import { Alert, Badge, Button, Dialog, Field, IconButton, TextArea, TextInput } from "../ui";
import { WorkflowPreviewButton, WorkflowPreviewDisclosure } from "./WorkflowTargetPreview";
import { PageHeader } from "../patterns/PageHeader";
import { Table, type Column } from "../patterns/Table";

export const CRON_PRESETS: { label: string; cron: string }[] = [
  { label: "Hourly", cron: "0 * * * *" },
  { label: "Daily 08:00", cron: "0 8 * * *" },
  { label: "Weekdays 08:00", cron: "0 8 * * 1-5" },
  { label: "Monthly", cron: "0 8 1 * *" },
];

function browserZone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

export function formatFireTime(iso: string | null, timeZone: string, locale: string): string {
  if (!iso) return "—";
  const date = new Date(iso);
  const opts: Intl.DateTimeFormatOptions = {
    weekday: "short",
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  };
  try {
    return date.toLocaleString(locale, { ...opts, timeZone });
  } catch {
    return date.toLocaleString(locale, opts);
  }
}

interface Draft {
  id: string | null;
  name: string;
  workflow: string;
  cron: string;
  timezone: string;
  input: string;
  enabled: boolean;
}

function emptyDraft(): Draft {
  return {
    id: null,
    name: "",
    workflow: "",
    cron: CRON_PRESETS[1].cron,
    timezone: browserZone(),
    input: "{}",
    enabled: true,
  };
}

function draftFrom(s: WorkflowSchedule): Draft {
  return {
    id: s.id,
    name: s.name,
    workflow: s.workflow,
    cron: s.cron,
    timezone: s.timezone,
    input: JSON.stringify(s.input ?? {}, null, 2),
    enabled: s.enabled,
  };
}

function EnabledSwitch({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={cn(
        "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border border-border transition",
        checked ? "bg-accent" : "bg-muted",
      )}
    >
      <span
        className={cn(
          "inline-block h-3.5 w-3.5 rounded-full bg-card shadow-sm transition",
          checked ? "translate-x-[18px]" : "translate-x-0.5",
        )}
      />
    </button>
  );
}

export function Schedules({ active }: { active: boolean }) {
  const { t, locale } = useI18n();
  const { toast } = useToast();
  const schedules = usePolling(listWorkflowSchedules, 30_000, active);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [deleting, setDeleting] = useState<WorkflowSchedule | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  async function act(id: string, fn: () => Promise<unknown>, success: string) {
    setBusy(id);
    try {
      await fn();
      toast({ title: t(success), tone: "success" });
      schedules.refresh();
    } catch (err) {
      toast({ title: t("Action failed"), description: toUserMessage(err), tone: "error" });
    } finally {
      setBusy(null);
    }
  }

  const columns: Column<WorkflowSchedule>[] = [
    {
      key: "name",
      header: "Name",
      sortAccessor: (s) => s.name,
      render: (s) => <span className="font-medium text-foreground">{s.name}</span>,
    },
    {
      key: "workflow",
      header: "Workflow",
      sortAccessor: (s) => s.workflow,
      render: (s) => <WorkflowPreviewButton name={s.workflow} />,
    },
    {
      key: "cron",
      header: "Schedule",
      render: (s) => (
        <div className="min-w-0">
          <div className="text-xs text-foreground">{t(s.description)}</div>
          <div className="font-mono text-[11px] text-muted-foreground">
            {s.cron} · {s.timezone}
          </div>
        </div>
      ),
    },
    {
      key: "next",
      header: "Next run",
      sortAccessor: (s) => s.next_fire_at,
      render: (s) =>
        s.enabled ? (
          <span className="text-xs tabular-nums">
            {formatFireTime(s.next_fire_at, s.timezone, locale)}
          </span>
        ) : (
          <span className="text-xs text-muted-foreground">{t("Paused")}</span>
        ),
    },
    {
      key: "last",
      header: "Last triggered",
      sortAccessor: (s) => s.last_fired_at,
      render: (s) => (
        <div className="flex items-center gap-2">
          <span className="text-xs tabular-nums">
            {s.last_fired_at ? formatFireTime(s.last_fired_at, s.timezone, locale) : t("Never")}
          </span>
          {s.last_error && (
            <span title={s.last_error}>
              <Badge tone="err">{t("error")}</Badge>
            </span>
          )}
        </div>
      ),
    },
    {
      key: "enabled",
      header: "Enabled",
      render: (s) => (
        <EnabledSwitch
          checked={s.enabled}
          label={t("Enable {name}", { name: s.name })}
          onChange={(enabled) =>
            act(
              s.id,
              () => updateWorkflowSchedule(s.id, { enabled }),
              enabled ? "Schedule resumed" : "Schedule paused",
            )
          }
        />
      ),
    },
    {
      key: "actions",
      header: "",
      className: "text-right",
      render: (s) => (
        <div className="flex justify-end gap-1.5">
          <Button
            size="sm"
            variant="secondary"
            loading={busy === s.id}
            onClick={() => act(s.id, () => triggerWorkflowSchedule(s.id), "Run queued")}
          >
            <Play className="h-3.5 w-3.5" />
            Run now
          </Button>
          <IconButton
            label="Edit schedule"
            className="h-8 w-8"
            onClick={() => setDraft(draftFrom(s))}
          >
            <Pencil className="h-3.5 w-3.5" />
          </IconButton>
          <IconButton label="Delete schedule" className="h-8 w-8" onClick={() => setDeleting(s)}>
            <Trash2 className="h-3.5 w-3.5" />
          </IconButton>
        </div>
      ),
    },
  ];

  return (
    <div>
      <PageHeader
        title="Schedules"
        subtitle="Run workflows on a schedule."
        actions={
          <Button size="sm" onClick={() => setDraft(emptyDraft())}>
            <Plus className="h-4 w-4" />
            New schedule
          </Button>
        }
      />

      <Table
        columns={columns}
        rows={schedules.data}
        loading={schedules.loading}
        error={schedules.error}
        getRowKey={(s) => s.id}
        emptyLabel="No schedules yet"
        emptyDescription="Create a schedule to run a workflow every hour, every weekday morning or once a month."
        emptyIcon={<CalendarClock className="h-5 w-5" />}
      />

      {draft && (
        <ScheduleDialog
          draft={draft}
          onClose={() => setDraft(null)}
          onSaved={() => {
            setDraft(null);
            schedules.refresh();
          }}
        />
      )}

      <Dialog
        open={deleting !== null}
        onClose={() => setDeleting(null)}
        title="Delete schedule"
        subtitle={deleting?.name}
        footer={
          <>
            <Button size="sm" variant="secondary" onClick={() => setDeleting(null)}>
              Cancel
            </Button>
            <Button
              size="sm"
              variant="danger"
              onClick={() => {
                const target = deleting;
                setDeleting(null);
                if (target) {
                  void act(target.id, () => deleteWorkflowSchedule(target.id), "Schedule deleted");
                }
              }}
            >
              Delete
            </Button>
          </>
        }
      >
        <p className="text-sm text-muted-foreground">
          {t("The workflow stops running on this schedule. Past runs are kept.")}
        </p>
      </Dialog>
    </div>
  );
}

function useCronPreview(cron: string, timezone: string) {
  const [preview, setPreview] = useState<SchedulePreview | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!cron.trim()) {
      setPreview(null);
      setError(null);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      previewWorkflowSchedule(cron.trim(), timezone.trim() || "UTC")
        .then((p) => {
          if (cancelled) return;
          setPreview(p);
          setError(null);
        })
        .catch((err: unknown) => {
          if (cancelled) return;
          setPreview(null);
          setError(toUserMessage(err));
        });
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [cron, timezone]);

  return { preview, error };
}

function ScheduleDialog({
  draft: initial,
  onClose,
  onSaved,
}: {
  draft: Draft;
  onClose: () => void;
  onSaved: () => void;
}) {
  const { t, locale } = useI18n();
  const { toast } = useToast();
  const [d, setD] = useState<Draft>(initial);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { preview, error: previewError } = useCronPreview(d.cron, d.timezone);
  const set = (patch: Partial<Draft>) => setD((cur) => ({ ...cur, ...patch }));

  async function save() {
    let input: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(d.input.trim() || "{}");
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
      input = parsed as Record<string, unknown>;
    } catch {
      setError(t("Input must be a JSON object."));
      return;
    }
    const body = {
      name: d.name.trim(),
      workflow: d.workflow.trim(),
      cron: d.cron.trim(),
      timezone: d.timezone.trim() || "UTC",
      input,
      enabled: d.enabled,
    };
    setSaving(true);
    setError(null);
    try {
      if (d.id) await updateWorkflowSchedule(d.id, body);
      else await createWorkflowSchedule(body);
      toast({ title: t(d.id ? "Schedule saved" : "Schedule created"), tone: "success" });
      onSaved();
    } catch (err) {
      setError(toUserMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const canSave = Boolean(d.name.trim() && d.workflow.trim() && d.cron.trim() && !previewError);

  return (
    <Dialog
      open
      onClose={onClose}
      title={d.id ? "Edit schedule" : "New schedule"}
      className="max-w-lg"
      footer={
        <>
          <Button size="sm" variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button size="sm" onClick={save} loading={saving} disabled={!canSave}>
            {d.id ? "Save" : "Create schedule"}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Name" htmlFor="schedule-name" required>
            <TextInput
              id="schedule-name"
              value={d.name}
              placeholder={t("Nightly invoice intake")}
              onChange={(e) => set({ name: e.target.value })}
            />
          </Field>
          <Field label="Workflow" htmlFor="schedule-workflow" required>
            <TextInput
              id="schedule-workflow"
              value={d.workflow}
              placeholder="invoice-intake"
              className="font-mono"
              onChange={(e) => set({ workflow: e.target.value })}
            />
            <WorkflowPreviewDisclosure name={d.workflow} />
          </Field>
        </div>

        <div>
          <div className="mb-1.5 text-xs font-medium text-foreground">{t("Repeat")}</div>
          <div className="flex flex-wrap gap-1.5">
            {CRON_PRESETS.map((p) => (
              <button
                key={p.cron}
                type="button"
                onClick={() => set({ cron: p.cron })}
                aria-pressed={d.cron.trim() === p.cron}
                className={cn(
                  "rounded-md border px-2.5 py-1 text-xs transition",
                  d.cron.trim() === p.cron
                    ? "border-accent bg-accent/10 text-foreground"
                    : "border-border bg-card text-muted-foreground hover:bg-muted hover:text-foreground",
                )}
              >
                {t(p.label)}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <Field
            label="Cron expression"
            htmlFor="schedule-cron"
            hint="minute hour day month weekday"
            required
          >
            <TextInput
              id="schedule-cron"
              value={d.cron}
              className="font-mono"
              onChange={(e) => set({ cron: e.target.value })}
            />
          </Field>
          <Field label="Timezone" htmlFor="schedule-tz" hint="IANA name, e.g. Europe/Paris">
            <TextInput
              id="schedule-tz"
              value={d.timezone}
              onChange={(e) => set({ timezone: e.target.value })}
            />
          </Field>
        </div>

        <div
          className="rounded-md border border-border bg-muted/30 px-3 py-2.5"
          aria-live="polite"
          data-testid="cron-preview"
        >
          {previewError ? (
            <p className="text-xs text-rose-600 dark:text-rose-400">{previewError}</p>
          ) : preview ? (
            <>
              <p className="text-xs font-medium text-foreground">{t(preview.description)}</p>
              <ul className="mt-1.5 space-y-0.5">
                {preview.next_fire_times.map((iso) => (
                  <li key={iso} className="text-xs tabular-nums text-muted-foreground">
                    {formatFireTime(iso, preview.timezone, locale)}
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="text-xs text-muted-foreground">{t("Next runs appear here.")}</p>
          )}
        </div>

        <Field
          label="Input (JSON)"
          htmlFor="schedule-input"
          hint="Passed to the workflow as its input."
        >
          <TextArea
            id="schedule-input"
            rows={4}
            value={d.input}
            className="font-mono text-xs"
            onChange={(e) => set({ input: e.target.value })}
          />
        </Field>

        {error && <Alert tone="err">{error}</Alert>}
      </div>
    </Dialog>
  );
}
