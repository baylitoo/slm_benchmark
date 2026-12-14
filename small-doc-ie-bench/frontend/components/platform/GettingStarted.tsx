"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { CheckCircle2, Circle, CircleSlash, ExternalLink, RefreshCw } from "lucide-react";
import { detectOnboarding, type OnboardingState, type StepDetection, type StepId } from "@/lib/api/onboarding";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";
import { PageHeader } from "../patterns/PageHeader";
import { Alert, Badge, Button, Card, Checkbox, Skeleton, type BadgeTone } from "../ui";
import {
  RECOMMENDED_MODELS,
  STEPS,
  computeProgress,
  loadOnboarding,
  saveOnboarding,
  type StepDef,
  type StoredOnboarding,
} from "./onboarding/steps";
import { TryChat, TryParse, TryPii } from "./onboarding/Tries";

const STATUS_VIEW: Record<StepDetection["status"], { label: string; tone: BadgeTone }> = {
  done: { label: "Done", tone: "ok" },
  todo: { label: "To do", tone: "neutral" },
  unknown: { label: "Unavailable", tone: "warn" },
};

function StatusIcon({ status }: { status: StepDetection["status"] }) {
  if (status === "done") return <CheckCircle2 className="h-5 w-5 text-emerald-500" aria-hidden />;
  if (status === "unknown") return <CircleSlash className="h-5 w-5 text-muted-foreground/60" aria-hidden />;
  return <Circle className="h-5 w-5 text-muted-foreground" aria-hidden />;
}

function StepRow({
  step,
  detection,
  open,
  onToggleTry,
  onNavigate,
  tryPanel,
}: {
  step: StepDef;
  detection: StepDetection | undefined;
  open: boolean;
  onToggleTry: () => void;
  onNavigate: (href: string) => void;
  tryPanel: React.ReactNode;
}) {
  const { t } = useI18n();
  const status = detection?.status;
  const view = status ? STATUS_VIEW[status] : null;
  return (
    <li data-testid={`step-${step.id}`} data-status={status ?? "checking"} className="px-6 py-4">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 shrink-0">
          {status ? <StatusIcon status={status} /> : <Skeleton className="h-5 w-5 rounded-full" />}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <p className={cn("text-sm font-medium", status === "done" ? "text-muted-foreground" : "text-foreground")}>
              {t(step.title)}
            </p>
            <span className="text-xs text-muted-foreground">{t(step.product)}</span>
          </div>
          <p className="mt-0.5 text-xs text-muted-foreground">{t(step.why)}</p>
          {detection?.note && (
            <p className="mt-1 text-xs text-foreground/80">{t(detection.note, detection.vars)}</p>
          )}
        </div>
        <div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
          {view ? <Badge tone={view.tone}>{view.label}</Badge> : <Badge>Checking</Badge>}
          {step.tryKind && status !== "unknown" && (
            <Button size="sm" variant="ghost" onClick={onToggleTry} aria-expanded={open}>
              {open ? "Close" : "Try now"}
            </Button>
          )}
          <Button size="sm" variant={status === "done" ? "ghost" : "secondary"} onClick={() => onNavigate(step.action.href)}>
            {step.action.label}
          </Button>
          <a
            href={step.docs}
            target="_blank"
            rel="noreferrer"
            className="inline-flex h-8 items-center gap-1 rounded-md px-2 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
          >
            {t("Docs")}
            <ExternalLink className="h-3 w-3" aria-hidden />
          </a>
        </div>
      </div>
      {open && <div className="pl-8">{tryPanel}</div>}
    </li>
  );
}

export function GettingStarted({ active }: { active: boolean }) {
  const { t } = useI18n();
  const router = useRouter();
  const [stored, setStored] = useState<StoredOnboarding | null>(null);
  const [state, setState] = useState<OnboardingState | null>(null);
  const [checking, setChecking] = useState(false);
  const [openTry, setOpenTry] = useState<StepId | null>(null);

  useEffect(() => setStored(loadOnboarding()), []);

  const update = useCallback((next: StoredOnboarding) => {
    setStored(next);
    saveOnboarding(next);
  }, []);

  const detect = useCallback(async (done: StoredOnboarding["done"]) => {
    setChecking(true);
    try {
      setState(await detectOnboarding(done));
    } finally {
      setChecking(false);
    }
  }, []);

  // Re-detect each time the page becomes visible: the user may have finished a
  // step in another section since the last look.
  const storedReady = stored !== null;
  useEffect(() => {
    if (active && storedReady) void detect(loadOnboarding().done);
  }, [active, storedReady, detect]);

  // A key saved or cleared from the top bar changes what every probe can see.
  useEffect(() => {
    if (!active || !storedReady) return;
    const redetect = () => void detect(loadOnboarding().done);
    window.addEventListener("docie:api-key-changed", redetect);
    window.addEventListener("storage", redetect);
    return () => {
      window.removeEventListener("docie:api-key-changed", redetect);
      window.removeEventListener("storage", redetect);
    };
  }, [active, storedReady, detect]);

  const steps = useMemo(() => {
    const out: Partial<Record<StepId, StepDetection>> = { ...state?.steps };
    for (const id of Object.keys(stored?.done ?? {}) as StepId[]) {
      if (stored?.done[id]) out[id] = { status: "done", note: "Completed here" };
    }
    return out;
  }, [state, stored]);

  const progress = computeProgress(state ? steps : {});
  const unknownCount = state ? Object.values(steps).filter((s) => s?.status === "unknown").length : 0;
  const hideCompleted = stored?.hideCompleted ?? false;
  const visible = STEPS.filter((s) => !(hideCompleted && steps[s.id]?.status === "done"));

  const markDone = (id: StepId) => {
    const base = stored ?? loadOnboarding();
    if (base.done[id]) return;
    update({ ...base, done: { ...base.done, [id]: new Date().toISOString() } });
  };

  const navigate = (href: string) => router.push(href);

  const tryPanel = (step: StepDef) => {
    if (step.tryKind === "pii") return <TryPii onDone={() => markDone("pii")} />;
    if (step.tryKind === "parse") return <TryParse onDone={() => markDone("parse")} />;
    if (step.tryKind === "chat") return <TryChat models={state?.chatModels ?? []} onDone={() => markDone("chat")} />;
    return null;
  };

  const deployed = (state?.deployed ?? []).map((n) => n.toLowerCase());

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <PageHeader
        title="Getting started"
        subtitle="Set up keys and models, then make a first call with each product. Progress is detected from this server."
        actions={
          <Button variant="secondary" size="sm" onClick={() => void detect(stored?.done ?? {})} loading={checking}>
            {!checking && <RefreshCw className="h-3.5 w-3.5" aria-hidden />}
            Re-check
          </Button>
        }
      />

      <Card bodyClassName="pt-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-muted-foreground">{t("Progress")}</p>
            <p className="mt-1 text-2xl font-semibold text-foreground" data-testid="progress-label">
              {state ? t("{done} of {total} steps complete", { done: progress.done, total: progress.total }) : t("Checking…")}
            </p>
          </div>
          <Checkbox
            label="Hide completed"
            checked={hideCompleted}
            onChange={(e) => stored && update({ ...stored, hideCompleted: e.target.checked })}
          />
        </div>
        <div
          role="progressbar"
          aria-label={t("Onboarding progress")}
          aria-valuenow={progress.pct}
          aria-valuemin={0}
          aria-valuemax={100}
          className="mt-3 h-2 w-full overflow-hidden rounded-full bg-muted"
        >
          <div className="h-full rounded-full bg-accent transition-all duration-500" style={{ width: `${progress.pct}%` }} />
        </div>
        {unknownCount > 0 && (
          <p className="mt-2 text-xs text-muted-foreground">
            {t(
              unknownCount === 1
                ? "{count} step can't be checked on this server and is left out of the total."
                : "{count} steps can't be checked on this server and are left out of the total.",
              { count: unknownCount },
            )}
          </p>
        )}
      </Card>

      {state && progress.total > 0 && progress.done === progress.total && (
        <Alert tone="info">You're all set. Every available step is complete.</Alert>
      )}

      <Card title="Checklist" subtitle="Each step links to where it is done, with a quick inline try where possible." bodyClassName="px-0 pb-0">
        {visible.length === 0 ? (
          <p className="px-6 pb-6 text-sm text-muted-foreground">{t("Every step is complete. Turn off “Hide completed” to see them.")}</p>
        ) : (
          <ul className="divide-y divide-border border-t border-border">
            {visible.map((step) => (
              <StepRow
                key={step.id}
                step={step}
                detection={state ? steps[step.id] : undefined}
                open={openTry === step.id}
                onToggleTry={() => setOpenTry((cur) => (cur === step.id ? null : step.id))}
                onNavigate={navigate}
                tryPanel={tryPanel(step)}
              />
            ))}
          </ul>
        )}
      </Card>

      <Card
        title="Recommended models for your use"
        subtitle="Small models that run on your own servers. Deploy them from the Catalog."
        actions={
          <Button size="sm" variant="secondary" onClick={() => navigate("/deploy/catalog")}>
            Open Catalog
          </Button>
        }
      >
        <div className="grid gap-3 sm:grid-cols-3">
          {RECOMMENDED_MODELS.map((m) => {
            const isDeployed = deployed.some((n) => n.includes(m.match));
            return (
              <button
                key={m.name}
                type="button"
                onClick={() => navigate("/deploy/catalog")}
                className="rounded-lg border border-border bg-card px-4 py-3 text-left transition hover:border-accent/40 hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-sm font-medium text-foreground">{m.name}</span>
                  {isDeployed && <Badge tone="ok">Deployed</Badge>}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{t(m.use)}</p>
              </button>
            );
          })}
        </div>
      </Card>
    </div>
  );
}
