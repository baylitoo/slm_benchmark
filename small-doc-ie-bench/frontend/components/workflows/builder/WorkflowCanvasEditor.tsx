"use client";

import {
  ArrowLeft,
  Download,
  ExternalLink,
  LayoutTemplate,
  Lock,
  Play,
  Save,
  Upload,
  MessageSquareText,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { getAgents } from "@/lib/api/agents";
import { ApiUnavailable } from "@/lib/api/core";
import { listModelProfiles } from "@/lib/api/modelProfiles";
import { listDynamicSchemas, listSchemas } from "@/lib/api/schemas";
import { deploymentServesAny, transcriptionDeploymentNames } from "@/lib/api/helpers";
import {
  getDeployments,
  getFamilies,
  getStore,
  type DeploymentRecord,
  type ModelFamily,
  type StoreEntry,
} from "@/lib/api/serving";
import {
  createWorkflowDefinition,
  getWorkflowRun,
  listConnectorNamesIfAvailable,
  listWorkflowRunsIfAvailable,
  startWorkflowRun,
  updateWorkflowDefinition,
  validateWorkflowDefinition,
  type BuilderRun,
  type StepKindInfo,
  type WorkflowDefinition,
  type WorkflowDefinitionInput,
  type WorkflowStepKind,
} from "@/lib/api/workflows";
import { useAsync } from "@/lib/useAsync";
import { useI18n } from "@/lib/i18n";
import { Alert, Badge, Button, TextInput } from "../../ui";
import { BottomDock, type DockTab } from "./BottomDock";
import { Canvas } from "./Canvas";
import {
  START,
  WORKFLOW_NAME_RE,
  addNote,
  addStep,
  canvasLayout,
  disconnect,
  externalWriteSteps,
  fromSpec,
  isNoteId,
  isRunActive,
  lastStepId,
  parseSpecJson,
  pasteSteps,
  planRun,
  planStepTest,
  removeSteps,
  renameStep,
  runOverlay,
  sanitizeStepId,
  serverProblem,
  setLabel,
  toSpec,
  validateDoc,
  type AddStepOptions,
  type BuilderDoc,
  type BuilderStep,
  type NodeRunState,
  type Problem,
  type RunPlan,
  type XY,
} from "./graph";
import { TemplateDialog, TriggersPopover, useTriggerInfo } from "./HeaderExtras";
import { Inspector, type InspectorTab } from "./Inspector";
import { Palette } from "./Palette";
import type { PickerOptions } from "./ParamField";
import { RunDialog, type RunMode } from "./RunDialog";
import { NODE_H, NODE_W } from "./StepCard";

const POLL_MS = 1000;
const DRAFT_PREFIX = "adbi.workflow-draft:";
const WIDTH_KEY = "adbi.workflow-builder.inspector-width";
const UNAVAILABLE = "The workflow executor is not available yet on this server.";

interface StoredDraft {
  spec: WorkflowDefinitionInput;
  baseVersion: number | null;
  savedAt: string;
}

function draftKey(savedName: string | null): string {
  return `${DRAFT_PREFIX}${savedName ?? "(new)"}`;
}

function readDraft(key: string): StoredDraft | null {
  try {
    const raw = window.localStorage.getItem(key);
    const parsed = raw ? (JSON.parse(raw) as StoredDraft) : null;
    return parsed && Array.isArray(parsed.spec?.steps) ? parsed : null;
  } catch {
    return null;
  }
}

function writeDraft(key: string, draft: StoredDraft | null): void {
  try {
    if (draft) window.localStorage.setItem(key, JSON.stringify(draft));
    else window.localStorage.removeItem(key);
  } catch {
    // Storage full or disabled: the editor still works, only the safety net is gone.
  }
}

interface History {
  past: BuilderDoc[];
  present: BuilderDoc;
  future: BuilderDoc[];
}

const structureOf = (doc: BuilderDoc) =>
  doc.steps.map((s) => `${s.id}<${s.needs.join(",")}@${s.branch?.name ?? ""}`).join("|");

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function names<T>(call: () => Promise<T[]>, pick: (item: T) => string | undefined) {
  return () =>
    call().then(
      (items) => items.map(pick).filter((n): n is string => !!n),
      () => [] as string[],
    );
}

/** Deployments split by what answers them: speech models only answer
 * /v1/audio/transcriptions, so they get their own picker. */
export function modelPickers(
  deployments: DeploymentRecord[] | null | undefined,
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
  profiles: string[] | null | undefined,
): { model: string[]; speech_model: string[] } {
  const speechNames = transcriptionDeploymentNames(store, families);
  const named = (deployments ?? []).filter((d) => d.spec?.name);
  const nameOf = (d: DeploymentRecord) => d.spec?.name ?? "";
  return {
    model: [
      ...new Set([
        ...named.filter((d) => !deploymentServesAny(d, speechNames)).map(nameOf),
        ...(profiles ?? []),
      ]),
    ],
    speech_model: named.filter((d) => deploymentServesAny(d, speechNames)).map(nameOf),
  };
}

function usePickers(): PickerOptions {
  const deployments = useAsync("workflows:builder:deployments", () =>
    getDeployments().catch(() => []),
  );
  const store = useAsync("workflows:builder:store", () => getStore().catch(() => []));
  const families = useAsync("workflows:builder:families", () => getFamilies().catch(() => []));
  const profiles = useAsync(
    "workflows:builder:profiles",
    names(listModelProfiles, (p) => p.name),
  );
  const schemas = useAsync(
    "workflows:builder:schemas",
    names(listSchemas, (s) => s),
  );
  const dynamic = useAsync(
    "workflows:builder:dynamic-schemas",
    names(listDynamicSchemas, (s) => s.name),
  );
  const agents = useAsync(
    "workflows:builder:agents",
    names(getAgents, (a) => a.name),
  );
  const connectors = useAsync("workflows:builder:connectors", () =>
    listConnectorNamesIfAvailable().then(
      (list) => list ?? [],
      () => [] as string[],
    ),
  );
  return useMemo(() => {
    return {
      ...modelPickers(deployments.data, store.data, families.data, profiles.data),
      schema: [...new Set([...(schemas.data ?? []), ...(dynamic.data ?? [])])],
      agent: agents.data ?? [],
      connector: connectors.data ?? [],
    };
  }, [
    deployments.data,
    store.data,
    families.data,
    profiles.data,
    schemas.data,
    dynamic.data,
    agents.data,
    connectors.data,
  ]);
}

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)
  );
}

const ASSISTANT_OPEN_KEY = "adbi.workflows.assistantOpen";

/** What a panel docked beside the inspector gets to read and do. */
export interface EditorSlotApi {
  /** The workflow as it is on the canvas (unsaved edits included). */
  spec: WorkflowDefinitionInput;
  catalog: StepKindInfo[];
  /** Replaces the workflow with `spec`, as one undo step. Ends any preview. */
  apply: (spec: WorkflowDefinitionInput) => void;
  /** Shows `spec` on the canvas as a proposal, read-only; `null` ends the preview. */
  preview: (spec: WorkflowDefinitionInput | null) => void;
  /** The proposal on the canvas, if any. */
  previewing: WorkflowDefinitionInput | null;
}

/**
 * The canvas editor of one workflow: palette, canvas, inspector, and the panel
 * under them.
 *
 * A proposal (`previewSpec`, or `preview()` from the docked panel) is drawn in
 * place of the workflow, read-only, under a banner with Apply and Discard. It
 * never touches the undo history or the saved draft: Discard shows the
 * workflow again exactly as it was, Apply replaces it as one undo step.
 */
export function WorkflowCanvasEditor({
  initial,
  version: initialVersion,
  catalog,
  active,
  onClose,
  onSaved,
  previewSpec,
  onPreviewApply,
  onPreviewDiscard,
  assistantSlot,
}: {
  initial: WorkflowDefinitionInput;
  /** null for a workflow that was never saved. */
  version: number | null;
  catalog: StepKindInfo[];
  active: boolean;
  onClose: () => void;
  onSaved: (saved: WorkflowDefinition) => void;
  /** A proposed workflow to preview, owned by the caller; wins over `preview()`. */
  previewSpec?: WorkflowDefinitionInput | null;
  onPreviewApply?: (spec: WorkflowDefinitionInput) => void;
  onPreviewDiscard?: () => void;
  /** A side panel docked to the right of the inspector (the workflow assistant). */
  assistantSlot?: (api: EditorSlotApi) => ReactNode;
}) {
  const { t } = useI18n();
  const pickers = usePickers();

  const [history, setHistory] = useState<History>(() => ({
    past: [],
    present: fromSpec(initial),
    future: [],
  }));
  const doc = history.present;
  const docRef = useRef(doc);
  docRef.current = doc;
  const coalesce = useRef<{ key: string; at: number } | null>(null);
  // A draft found on open, offered until the user restores it, discards it or edits.
  const [pendingDraft, setPendingDraft] = useState<StoredDraft | null>(null);

  const [version, setVersion] = useState(initialVersion);
  const [savedName, setSavedName] = useState(initialVersion === null ? null : initial.name);
  const [baseline, setBaseline] = useState(() =>
    initialVersion === null ? "" : JSON.stringify(toSpec(fromSpec(initial))),
  );
  const [serverProblems, setServerProblems] = useState<Problem[]>([]);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<{ tone: "info" | "err"; text: string } | null>(null);

  // A confirmation fades by itself; an error stays until the next action.
  useEffect(() => {
    if (notice?.tone !== "info") return;
    const handle = window.setTimeout(() => setNotice(null), 4000);
    return () => window.clearTimeout(handle);
  }, [notice]);

  const [selection, setSelection] = useState<string[]>([]);
  const [selectedEdge, setSelectedEdge] = useState<string | null>(null);
  const [toolbarHost, setToolbarHost] = useState<HTMLDivElement | null>(null);
  const [tab, setTab] = useState<InspectorTab>("settings");
  const [focus, setFocus] = useState<{ field: string; tick: number } | null>(null);
  const [focusNode, setFocusNode] = useState<{ id: string; tick: number } | null>(null);
  const [dockTab, setDockTab] = useState<DockTab>("problems");
  const [dockOpen, setDockOpen] = useState(false);
  const [templateOpen, setTemplateOpen] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(
    () => typeof window !== "undefined" && window.localStorage.getItem(ASSISTANT_OPEN_KEY) === "1",
  );
  const toggleAssistant = useCallback(() => {
    setAssistantOpen((open) => {
      window.localStorage.setItem(ASSISTANT_OPEN_KEY, open ? "0" : "1");
      return !open;
    });
  }, []);
  const clipboard = useRef<BuilderStep[]>([]);
  const importRef = useRef<HTMLInputElement>(null);

  const trigger = useTriggerInfo(savedName);
  const [inspectorWidth, setInspectorWidth] = useState(360);
  useEffect(() => {
    const stored = Number(window.localStorage.getItem(WIDTH_KEY));
    if (stored >= 280 && stored <= 720) setInspectorWidth(stored);
  }, []);

  // --- document edits, undo/redo -------------------------------------------------

  // While a proposal is previewed the workflow is frozen: only applying the
  // proposal (commitNow) may change it.
  const previewLock = useRef(false);
  const commitNow = useCallback((next: BuilderDoc, key?: string) => {
    setHistory((h) => {
      if (next === h.present) return h;
      // With auto layout on, a change of structure re-tidies the whole graph.
      const tidy = next.autoLayout && structureOf(next) !== structureOf(h.present);
      const present = tidy ? { ...next, positions: {} } : next;
      const now = Date.now();
      const merge =
        !!key && coalesce.current?.key === key && now - coalesce.current.at < 1500 && h.past.length > 0;
      coalesce.current = key ? { key, at: now } : null;
      return {
        past: merge ? h.past : [...h.past.slice(-99), h.present],
        present,
        future: [],
      };
    });
    setServerProblems([]);
    setPendingDraft(null);
  }, []);
  const commit = useCallback(
    (next: BuilderDoc, key?: string) => {
      if (!previewLock.current) commitNow(next, key);
    },
    [commitNow],
  );

  const undo = useCallback(() => {
    coalesce.current = null;
    setHistory((h) =>
      h.past.length
        ? { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] }
        : h,
    );
  }, []);

  const redo = useCallback(() => {
    coalesce.current = null;
    setHistory((h) =>
      h.future.length
        ? { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) }
        : h,
    );
  }, []);

  const spec = useMemo(() => toSpec(doc), [doc]);
  const serialized = useMemo(() => JSON.stringify(spec), [spec]);
  const dirty = serialized !== baseline;
  const localProblems = useMemo(() => validateDoc(doc, catalog), [doc, catalog]);
  const problems = useMemo(
    () => [...localProblems, ...serverProblems],
    [localProblems, serverProblems],
  );
  const errorCount = problems.filter((p) => p.level === "error").length;
  const writers = useMemo(() => externalWriteSteps(doc, catalog), [doc, catalog]);

  // --- proposal preview ----------------------------------------------------------

  const [ownProposal, setOwnProposal] = useState<WorkflowDefinitionInput | null>(null);
  const proposal = previewSpec ?? ownProposal;
  const previewing = proposal !== null;
  previewLock.current = previewing;
  const previewDoc = useMemo(
    () => (proposal ? { ...fromSpec(proposal), name: doc.name } : null),
    [proposal, doc.name],
  );
  const previewProblems = useMemo(
    () => (previewDoc ? validateDoc(previewDoc, catalog) : []),
    [previewDoc, catalog],
  );
  const shown = previewDoc ?? doc;
  const noCommit = useCallback(() => {}, []);

  const applySpec = useCallback(
    (next: WorkflowDefinitionInput) => {
      const current = docRef.current;
      commitNow({ ...fromSpec(next), name: current.name });
      setOwnProposal(null);
      setSelection([]);
      setSelectedEdge(null);
    },
    [commitNow],
  );
  const applyPreview = useCallback(() => {
    if (!proposal) return;
    applySpec(proposal);
    onPreviewApply?.(proposal);
  }, [applySpec, onPreviewApply, proposal]);
  const discardPreview = useCallback(() => {
    setOwnProposal(null);
    setSelection([]);
    setSelectedEdge(null);
    onPreviewDiscard?.();
  }, [onPreviewDiscard]);
  const startPreview = useCallback((next: WorkflowDefinitionInput | null) => {
    setOwnProposal(next);
    setSelection([]);
    setSelectedEdge(null);
  }, []);

  const select = useCallback((nodes: string[], edge: string | null) => {
    setSelection(nodes);
    setSelectedEdge(edge);
  }, []);

  const focusOn = useCallback((id: string, field?: string) => {
    setSelection([id]);
    setSelectedEdge(null);
    setFocusNode((f) => ({ id, tick: (f?.tick ?? 0) + 1 }));
    if (field) {
      setTab("settings");
      setFocus((f) => ({ field, tick: (f?.tick ?? 0) + 1 }));
    }
  }, []);

  const handleAdd = useCallback(
    (kind: WorkflowStepKind, options: AddStepOptions) => {
      const current = docRef.current;
      const single = selection.length === 1 && current.steps.some((s) => s.id === selection[0]);
      const resolved: AddStepOptions =
        options.after || options.onEdge
          ? { ...options }
          : { ...options, after: single ? selection[0] : (lastStepId(current) ?? START) };
      if (!current.autoLayout && !resolved.position) {
        const layout = canvasLayout(current);
        const at = (id: string): XY =>
          current.positions[id] ?? (id === START ? layout.start : (layout.nodes[id] ?? { x: 0, y: 0 }));
        const source = resolved.onEdge?.source ?? resolved.after ?? START;
        const spot = { x: at(source).x + NODE_W + 72, y: at(source).y };
        const taken = [START, ...current.steps.map((s) => s.id)].map(at);
        while (taken.some((p) => Math.abs(p.x - spot.x) < NODE_W && Math.abs(p.y - spot.y) < NODE_H)) {
          spot.y += NODE_H + 24;
        }
        resolved.position = spot;
      }
      const added = addStep(current, kind, catalog, resolved);
      commit(added.doc);
      setTab("settings");
      focusOn(added.id);
    },
    [catalog, commit, focusOn, selection],
  );

  // The name typed on a node is its label; the step id follows it when it can.
  const handleRename = useCallback(
    (from: string, typed: string) => {
      const to = sanitizeStepId(typed);
      const renamed = to && to !== from ? renameStep(docRef.current, from, to) : docRef.current;
      if (!to || (to !== from && renamed === docRef.current)) {
        setNotice({
          tone: "err",
          text: t("“{name}” is already used or is not a valid step name.", { name: typed }),
        });
        return;
      }
      commit(setLabel(renamed, to, typed));
      setSelection((ids) => ids.map((id) => (id === from ? to : id)));
    },
    [commit, t],
  );

  const removeSelected = useCallback(
    (ids: string[]) => {
      const current = docRef.current;
      const steps = ids.filter((id) => current.steps.some((s) => s.id === id));
      const notes = ids.filter(isNoteId);
      if (steps.length + notes.length === 0) return;
      const next = removeSteps(current, steps);
      commit({ ...next, notes: next.notes.filter((n) => !notes.includes(n.id)) });
      setSelection([]);
    },
    [commit],
  );

  const duplicate = useCallback(
    (ids: string[]) => {
      const current = docRef.current;
      const copied = current.steps.filter((s) => ids.includes(s.id));
      if (copied.length === 0) return;
      const pasted = pasteSteps(current, copied);
      commit(pasted.doc);
      setSelection(pasted.ids);
    },
    [commit],
  );

  // --- drafts --------------------------------------------------------------------

  const key = draftKey(savedName);
  useEffect(() => {
    const draft = readDraft(draftKey(initialVersion === null ? null : initial.name));
    const current = JSON.stringify(toSpec(fromSpec(initial)));
    if (draft && JSON.stringify(toSpec(fromSpec(draft.spec))) !== current) setPendingDraft(draft);
    // Only on open: later edits are the draft being written.
  }, []);

  useEffect(() => {
    if (pendingDraft) return;
    const handle = window.setTimeout(() => {
      writeDraft(
        key,
        dirty && history.past.length > 0
          ? { spec, baseVersion: version, savedAt: new Date().toISOString() }
          : null,
      );
    }, 400);
    return () => window.clearTimeout(handle);
  }, [spec, dirty, key, version, pendingDraft, history.past.length]);

  // --- save ----------------------------------------------------------------------

  const openProblems = useCallback(() => {
    setDockTab("problems");
    setDockOpen(true);
  }, []);

  const save = useCallback(async () => {
    const current = docRef.current;
    if (validateDoc(current, catalog).some((p) => p.level === "error")) {
      openProblems();
      setNotice({ tone: "err", text: t("Fix the problems listed below before saving.") });
      return;
    }
    const toSave = toSpec(current);
    setSaving(true);
    setNotice(null);
    try {
      const report = await validateWorkflowDefinition(toSave).catch((e) => {
        if (e instanceof ApiUnavailable) return { valid: true, errors: [] };
        throw e;
      });
      if (!report.valid) {
        setServerProblems(report.errors.map((issue) => serverProblem(issue, toSave)));
        openProblems();
        setNotice({ tone: "err", text: t("Fix the problems listed below before saving.") });
        return;
      }
      const saved =
        savedName === null
          ? await createWorkflowDefinition(toSave)
          : await updateWorkflowDefinition({ ...toSave, name: savedName });
      writeDraft(draftKey(savedName), null);
      writeDraft(draftKey(saved.name), null);
      setSavedName(saved.name);
      setVersion(saved.version);
      setBaseline(JSON.stringify(toSave));
      setNotice({ tone: "info", text: t("Saved version {version}.", { version: saved.version }) });
      onSaved(saved);
    } catch (e) {
      setNotice({ tone: "err", text: errorText(e) });
    } finally {
      setSaving(false);
    }
  }, [catalog, onSaved, openProblems, savedName, t]);

  // --- runs ----------------------------------------------------------------------

  const [run, setRun] = useState<BuilderRun | null>(null);
  const [plan, setPlan] = useState<RunPlan | null>(null);
  const [stepRuns, setStepRuns] = useState<Record<string, NodeRunState>>({});
  const [runDialog, setRunDialog] = useState<RunMode | null>(null);
  const [lastInput, setLastInput] = useState<Record<string, unknown>>({});
  const [runBusy, setRunBusy] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [testing, setTesting] = useState<string | null>(null);
  const [testNote, setTestNote] = useState<string | null>(null);
  const [runHistory, setRunHistory] = useState<BuilderRun[] | null>(null);
  const pollToken = useRef(0);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      pollToken.current += 1;
    };
  }, []);

  const refreshHistory = useCallback(async (name: string | null) => {
    if (!name) return;
    try {
      const runs = await listWorkflowRunsIfAvailable(name, { includeDryRuns: true });
      if (mounted.current) setRunHistory(runs ? runs.slice(0, 25) : null);
    } catch {
      // History is a convenience; the canvas works without it.
    }
  }, []);
  useEffect(() => {
    void refreshHistory(savedName);
  }, [savedName, refreshHistory]);

  const poll = useCallback(
    async (id: string, onUpdate: (run: BuilderRun) => void): Promise<void> => {
      const token = ++pollToken.current;
      for (;;) {
        let latest: BuilderRun;
        try {
          latest = await getWorkflowRun(id);
        } catch (e) {
          if (mounted.current && token === pollToken.current) setRunError(errorText(e));
          return;
        }
        if (!mounted.current || token !== pollToken.current) return;
        onUpdate(latest);
        if (!isRunActive(latest)) return;
        await new Promise((resolve) => window.setTimeout(resolve, POLL_MS));
        if (!mounted.current || token !== pollToken.current) return;
      }
    },
    [],
  );

  const overlay = useMemo(() => {
    const base = run ? runOverlay(doc, run, plan) : null;
    return base || Object.keys(stepRuns).length ? { ...(base ?? {}), ...stepRuns } : null;
  }, [doc, run, plan, stepRuns]);

  const openRun = useCallback(
    (mode: RunMode) => {
      setRunError(null);
      if (mode === "test" && validateDoc(docRef.current, catalog).some((p) => p.level === "error")) {
        openProblems();
        setNotice({ tone: "err", text: t("Fix the problems listed below before testing.") });
        return;
      }
      setRunDialog(mode);
    },
    [catalog, openProblems, t],
  );

  async function startRun(input: Record<string, unknown>) {
    const mode = runDialog;
    if (!mode) return;
    const current = docRef.current;
    const nextPlan = mode === "test" ? planRun(current, catalog, true) : null;
    if (nextPlan && nextPlan.spec.steps.length === 0) {
      setRunError(t("Nothing to test: every step writes outside the platform."));
      return;
    }
    const name = savedName ?? (WORKFLOW_NAME_RE.test(current.name.trim()) ? current.name.trim() : "draft");
    setRunBusy(true);
    setRunError(null);
    try {
      const started = await startWorkflowRun(
        name,
        nextPlan ? { input, spec: { ...nextPlan.spec, name }, dry_run: true } : { input },
      );
      setLastInput(input);
      setPlan(nextPlan);
      setStepRuns({});
      setRun({
        id: started.run_id,
        workflow: name,
        status: started.status ?? "queued",
        trigger: "manual",
        input,
        steps: [],
        created_at: new Date().toISOString(),
      });
      setRunDialog(null);
      setDockTab("run");
      setDockOpen(true);
      void poll(started.run_id, setRun).then(() => refreshHistory(savedName));
    } catch (e) {
      setRunError(e instanceof ApiUnavailable ? t(UNAVAILABLE) : errorText(e));
    } finally {
      setRunBusy(false);
    }
  }

  async function testStep(id: string) {
    setTestNote(null);
    const current = docRef.current;
    if (writers.includes(id)) {
      setTestNote(
        t("This step writes outside the platform: testing it alone would really send it. Use Run instead."),
      );
      return;
    }
    const single = planStepTest(current, id, run);
    if (!single) return;
    if (single.missing.length > 0) {
      setTestNote(
        t("Test or run the workflow first: this step reads {refs}, which has no recorded output.", {
          refs: single.missing.map((m) => `{{${m}}}`).join(", "),
        }),
      );
      return;
    }
    const name = savedName ?? (WORKFLOW_NAME_RE.test(current.name.trim()) ? current.name.trim() : "draft");
    setTesting(id);
    try {
      const started = await startWorkflowRun(name, {
        input: Object.keys(single.input).length ? single.input : lastInput,
        spec: { ...single.spec, name },
      });
      setStepRuns((s) => ({ ...s, [id]: { status: "running", durationMs: null } }));
      await poll(started.run_id, (latest) => {
        const state = runOverlay({ ...current, steps: current.steps.filter((s) => s.id === id) }, latest)[id];
        if (state) setStepRuns((s) => ({ ...s, [id]: state }));
      });
    } catch (e) {
      setTestNote(e instanceof ApiUnavailable ? t(UNAVAILABLE) : errorText(e));
    } finally {
      if (mounted.current) setTesting(null);
    }
  }

  // --- import / export / templates ----------------------------------------------

  function replaceWith(next: BuilderDoc) {
    // A proposal is on the canvas: decide on it first.
    if (previewing) return;
    const current = docRef.current;
    commit({ ...next, name: savedName ?? (next.name || current.name) });
    setSelection([]);
  }

  function exportJson() {
    const blob = new Blob([JSON.stringify(spec, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${spec.name || "workflow"}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  async function importJson(file: File) {
    const parsed = parseSpecJson(await file.text());
    if (!parsed.doc) {
      setNotice({ tone: "err", text: t(parsed.error ?? "This is not valid JSON.") });
      return;
    }
    replaceWith(parsed.doc);
    setNotice({ tone: "info", text: t("Imported {name}. Review it, then save.", { name: file.name }) });
  }

  // --- keyboard ------------------------------------------------------------------

  useEffect(() => {
    if (!active) return;
    function onKey(e: KeyboardEvent) {
      const mod = e.ctrlKey || e.metaKey;
      const letter = e.key.toLowerCase();
      if (mod && letter === "s") {
        e.preventDefault();
        if (dirty) void save();
        return;
      }
      if (isTyping(e.target) || runDialog || templateOpen) return;
      if (previewing) {
        if (e.key === "Escape") discardPreview();
        return;
      }
      const current = docRef.current;
      // Keys that remove things only act from the canvas, not from a focused button or tab.
      const onCanvas =
        e.target === document.body ||
        (e.target instanceof Element && e.target.closest(".react-flow") !== null);
      if (mod && letter === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if (mod && letter === "y") {
        e.preventDefault();
        redo();
      } else if (mod && letter === "c") {
        clipboard.current = current.steps.filter((s) => selection.includes(s.id));
      } else if (mod && letter === "v" && clipboard.current.length) {
        e.preventDefault();
        const pasted = pasteSteps(current, clipboard.current);
        commit(pasted.doc);
        setSelection(pasted.ids);
      } else if (mod && letter === "d") {
        e.preventDefault();
        duplicate(selection);
      } else if (mod && letter === "a") {
        e.preventDefault();
        setSelection(current.steps.map((s) => s.id));
      } else if ((e.key === "Delete" || e.key === "Backspace") && onCanvas) {
        if (selectedEdge) {
          const [source, target] = selectedEdge.split(">");
          commit(disconnect(current, source, target));
          setSelectedEdge(null);
        } else removeSelected(selection);
      } else if (e.key === "Escape") {
        setSelection([]);
        setSelectedEdge(null);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    active,
    commit,
    dirty,
    discardPreview,
    previewing,
    duplicate,
    redo,
    removeSelected,
    runDialog,
    save,
    selectedEdge,
    selection,
    templateOpen,
    undo,
  ]);

  // --- render --------------------------------------------------------------------

  const selectedId = selection.length === 1 && !isNoteId(selection[0]) ? selection[0] : null;
  const testPlan = useMemo(
    () => (runDialog === "test" ? planRun(doc, catalog, true) : null),
    [runDialog, doc, catalog],
  );

  function startResize(e: React.PointerEvent) {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = inspectorWidth;
    const onMove = (move: PointerEvent) =>
      setInspectorWidth(Math.min(720, Math.max(280, startWidth + (startX - move.clientX))));
    const onUp = (up: PointerEvent) => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      const width = Math.min(720, Math.max(280, startWidth + (startX - up.clientX)));
      window.localStorage.setItem(WIDTH_KEY, String(width));
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  return (
    <div className="workflow-canvas -mx-6 -my-5 flex h-[calc(100dvh-3.5rem)] min-h-[32rem] flex-col bg-background">
      <header className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-2 border-b border-border bg-card px-3 py-2">
        <Button size="sm" variant="ghost" onClick={onClose} aria-label="Back to workflows">
          <ArrowLeft className="h-4 w-4" />
        </Button>
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="flex items-center gap-2">
            {savedName ? (
              <span
                className="inline-flex items-center gap-1 font-mono text-sm font-semibold text-foreground"
                title={t("A saved workflow keeps its name.")}
              >
                {savedName}
                <Lock className="h-3 w-3 text-muted-foreground" />
              </span>
            ) : (
              <TextInput
                value={doc.name}
                aria-label="Workflow name"
                placeholder="workflow-name"
                onChange={(e) => commit({ ...doc, name: e.target.value }, "name")}
                className="h-7 w-56 font-mono text-sm font-semibold"
              />
            )}
            <Badge>{version === null ? "Draft" : t("v{version}", { version })}</Badge>
            {dirty && (
              <Badge tone="warn">
                <span>{t("Unsaved changes")}</span>
              </Badge>
            )}
            <button type="button" onClick={openProblems} className="shrink-0">
              {errorCount > 0 ? (
                <Badge tone="err">
                  <span>{t("{count} problems", { count: errorCount })}</span>
                </Badge>
              ) : (
                <Badge tone="ok">Valid</Badge>
              )}
            </button>
            {writers.length > 0 && (
              <Badge tone="warn">
                <ExternalLink className="h-3 w-3" />
                Makes external writes
              </Badge>
            )}
          </div>
          <input
            value={doc.description}
            aria-label={t("Workflow description")}
            placeholder={t("Add a description")}
            onChange={(e) => commit({ ...doc, description: e.target.value }, "description")}
            className="mt-0.5 w-full max-w-xl truncate bg-transparent text-xs text-muted-foreground placeholder:text-muted-foreground/70 focus:text-foreground focus:outline-none"
          />
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          <div ref={setToolbarHost} className="wf-header-tools contents" />
          {savedName && <TriggersPopover workflow={savedName} />}
          <Button size="sm" variant="ghost" onClick={() => setTemplateOpen(true)}>
            <LayoutTemplate className="h-3.5 w-3.5" />
            Use a template
          </Button>
          <Button size="sm" variant="ghost" onClick={() => importRef.current?.click()}>
            <Upload className="h-3.5 w-3.5" />
            Import
          </Button>
          <input
            ref={importRef}
            type="file"
            accept="application/json,.json"
            aria-label={t("Import a workflow JSON file")}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void importJson(file);
              e.target.value = "";
            }}
          />
          <Button size="sm" variant="ghost" onClick={exportJson}>
            <Download className="h-3.5 w-3.5" />
            Export
          </Button>
          {assistantSlot && (
            <Button
              size="sm"
              variant={assistantOpen ? "secondary" : "ghost"}
              aria-pressed={assistantOpen}
              onClick={toggleAssistant}
            >
              <MessageSquareText className="h-3.5 w-3.5" />
              Assistant
            </Button>
          )}
          <Button size="sm" variant="secondary" onClick={() => openRun("test")}>
            <Play className="h-3.5 w-3.5" />
            Test
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={savedName === null || dirty}
            title={
              savedName === null || dirty
                ? "Run starts the saved version: save first, or use Test."
                : undefined
            }
            onClick={() => openRun("run")}
          >
            <Play className="h-3.5 w-3.5" />
            Run
          </Button>
          <Button size="sm" onClick={() => void save()} loading={saving} disabled={!dirty && savedName !== null}>
            <Save className="h-3.5 w-3.5" />
            Save
          </Button>
        </div>
      </header>

      {pendingDraft && (
        <div className="flex flex-wrap items-center gap-3 border-b border-border bg-muted px-3 py-1.5 text-xs text-foreground">
          <span>
            {t("Unsaved changes from {when} were kept on this device.", {
              when: new Date(pendingDraft.savedAt).toLocaleString(),
            })}
            {pendingDraft.baseVersion !== version &&
              ` ${t("They were made on another version of this workflow.")}`}
          </span>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => {
              commit({ ...fromSpec(pendingDraft.spec), name: savedName ?? pendingDraft.spec.name });
              setPendingDraft(null);
            }}
          >
            Restore
          </Button>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              writeDraft(key, null);
              setPendingDraft(null);
            }}
          >
            Discard
          </Button>
        </div>
      )}
      {notice && (
        <div className="border-b border-border px-3 py-1.5">
          <Alert tone={notice.tone}>{notice.text}</Alert>
        </div>
      )}
      {previewing && (
        <div
          role="status"
          data-testid="proposal-banner"
          className="flex flex-wrap items-center gap-3 border-b border-accent/40 bg-accent/10 px-3 py-1.5 text-xs text-foreground"
        >
          <span className="font-semibold">{t("Previewing a proposal")}</span>
          <span className="text-muted-foreground">
            {t("The canvas shows the proposed workflow. Nothing is changed until you apply it.")}
          </span>
          <span className="ml-auto flex gap-2">
            <Button size="sm" onClick={applyPreview}>
              Apply
            </Button>
            <Button size="sm" variant="secondary" onClick={discardPreview}>
              Discard
            </Button>
          </span>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        <Palette
          catalog={catalog}
          onAdd={(kind) => {
            if (!previewing) handleAdd(kind, {});
          }}
          onSelectStart={() => focusOn(START)}
          onAddNote={() => commit(addNote(doc, { x: 0, y: -160 }).doc)}
        />
        <div className="flex min-w-0 flex-1 flex-col">
          {active && (
            <Canvas
              key={previewing ? "proposal" : "workflow"}
              doc={shown}
              catalog={catalog}
              problems={previewing ? previewProblems : problems}
              overlay={previewing ? null : overlay}
              readOnly={previewing}
              selection={selection}
              selectedEdge={selectedEdge}
              onSelect={select}
              commit={previewing ? noCommit : commit}
              onAddStep={handleAdd}
              onRename={handleRename}
              onEditCondition={(id) => focusOn(id, "when")}
              onUndo={undo}
              onRedo={redo}
              canUndo={history.past.length > 0}
              canRedo={history.future.length > 0}
              focusNode={focusNode}
              trigger={trigger}
              toolbarHost={toolbarHost}
            />
          )}
          <BottomDock
            tab={dockTab}
            onTab={setDockTab}
            open={dockOpen}
            onToggle={() => setDockOpen((v) => !v)}
            doc={doc}
            problems={problems}
            onFocusProblem={(problem) => {
              if (problem.nodeId) focusOn(problem.nodeId, problem.field);
              else select([], null);
            }}
            run={run}
            overlay={overlay}
            dryRun={plan !== null}
            onPickStep={(id) => {
              focusOn(id);
              setTab("run");
            }}
            history={runHistory}
            onReplay={(past) => {
              pollToken.current += 1;
              setPlan(null);
              setStepRuns({});
              setRun(past);
              setDockTab("run");
              if (isRunActive(past)) void poll(past.id, setRun);
            }}
            onApplyJson={replaceWith}
          />
        </div>
        <aside
          aria-label={t("Inspector")}
          style={{ width: inspectorWidth }}
          className="relative flex shrink-0 flex-col border-l border-border bg-card"
        >
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label={t("Resize the inspector")}
            onPointerDown={startResize}
            className="absolute inset-y-0 -left-1 z-10 w-2 cursor-col-resize transition hover:bg-accent/30"
          />
          <div className="scroll-thin flex min-h-0 flex-1 flex-col overflow-y-auto">
            {selection.length > 1 ? (
              <div className="space-y-3 p-3">
                <h2 className="text-sm font-semibold text-foreground">
                  {t("{count} items selected", { count: selection.length })}
                </h2>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={previewing}
                    onClick={() => duplicate(selection)}
                  >
                    Duplicate
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={previewing}
                    onClick={() => removeSelected(selection)}
                  >
                    Delete
                  </Button>
                </div>
              </div>
            ) : (
              <Inspector
                doc={shown}
                catalog={catalog}
                selectedId={selectedId}
                problems={previewing ? previewProblems : problems}
                pickers={pickers}
                tab={tab}
                onTab={setTab}
                runState={selectedId ? overlay?.[selectedId] : undefined}
                hasRun={run !== null}
                focus={focus}
                commit={previewing ? noCommit : commit}
                onDelete={(id) => {
                  if (!previewing) removeSelected([id]);
                }}
                onDuplicate={(id) => {
                  if (!previewing) duplicate([id]);
                }}
                onTestStep={(id) => void testStep(id)}
                testBusy={testing !== null}
                testNote={testNote}
              />
            )}
          </div>
        </aside>
        {assistantSlot && assistantOpen && (
          <aside
            aria-label={t("Assistant")}
            data-testid="assistant-slot"
            className="flex w-[22rem] shrink-0 flex-col border-l border-border bg-card"
          >
            {assistantSlot({
              spec,
              catalog,
              apply: applySpec,
              preview: startPreview,
              previewing: proposal,
            })}
          </aside>
        )}
      </div>

      {runDialog && (
        <RunDialog
          open
          mode={runDialog}
          fields={doc.inputs}
          initial={lastInput}
          simulated={testPlan?.simulated ?? []}
          blocked={testPlan?.blocked ?? []}
          busy={runBusy}
          error={runError}
          onClose={() => setRunDialog(null)}
          onStart={(input) => void startRun(input)}
        />
      )}
      <TemplateDialog
        open={templateOpen}
        onClose={() => setTemplateOpen(false)}
        onPick={(template) => {
          replaceWith(fromSpec(template));
          setTemplateOpen(false);
        }}
      />
    </div>
  );
}
