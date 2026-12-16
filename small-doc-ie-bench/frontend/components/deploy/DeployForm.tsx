"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Rocket,
  Eye,
  Cpu,
  Boxes,
  ChevronDown,
  ChevronRight,
  AlertCircle,
  Network,
} from "lucide-react";
import {
  getPorts,
  getFleet,
  deployModel,
  formatBytes,
  type FleetView,
  type StoreEntry,
  type PortsView as PortsViewData,
  type TriggerResponse,
} from "@/lib/api";
import { usePolling } from "@/lib/usePolling";
import { cn } from "@/lib/cn";
import { T } from "@/lib/i18n";
import { toUserMessage } from "@/lib/errors";
import { useToast } from "../Toast";
import {
  Alert,
  Badge,
  Button,
  Card,
  EmptyState,
  Field,
  Checkbox,
  Select,
  Skeleton,
  TextInput,
  ComingSoon,
} from "../ui";
import { LiveIndicator } from "../LiveIndicator";
import { ResultPanel } from "../ResultPanel";
import { POLL_MS } from "./shared";
import { PortsAdmin } from "./PortsAdmin";

// ---------------------------------------------------------------------------
// Deploy form (model picker + scoped runtime + advanced + progress)
// ---------------------------------------------------------------------------

const LLAMACPP_CACHE_TYPES = ["f32", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"] as const;

export function DeployForm({
  store,
  active,
  onDeployed,
}: {
  store: ReturnType<typeof usePolling<StoreEntry[]>>;
  active: boolean;
  onDeployed: () => void;
}) {
  const { toast } = useToast();
  const [selected, setSelected] = useState<string | null>(null);
  const [runtime, setRuntime] = useState<string>(""); // "" = auto / store-entry deploy
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [name, setName] = useState("");
  // Port is DISPLAY-ONLY until the operator edits it. `portDirty` gates whether
  // we send it at all: an untouched prefill closes the page-load race (a stale
  // recommendation between poll and submit) by sending NO port, letting the
  // worker allocate authoritatively at deploy time.
  const [port, setPort] = useState("");
  const [portDirty, setPortDirty] = useState(false);
  const [contextLength, setContextLength] = useState("8192");
  const [maxTokens, setMaxTokens] = useState("");
  // Target total instances (replicas) of the store model, load-balanced behind
  // one model id. Only sent for Auto (store-entry) deploys when > 1.
  const [replicas, setReplicas] = useState("1");
  // llama-server request slots (#248/#321). Only meaningful for llama.cpp —
  // shown for Auto (which resolves to llama.cpp for GGUF store models) and
  // for an explicit "llamacpp" runtime pick, never for vllm/ollama/remote.
  const [nParallel, setNParallel] = useState("1");
  const [batchSize, setBatchSize] = useState("");
  const [ubatchSize, setUbatchSize] = useState("");
  const [numa, setNuma] = useState("");
  const [cacheReuse, setCacheReuse] = useState("");
  const [chatTemplateFile, setChatTemplateFile] = useState("");
  const [cacheTypeK, setCacheTypeK] = useState("");
  const [cacheTypeV, setCacheTypeV] = useState("");
  const [reasoningBudget, setReasoningBudget] = useState("");
  const [reasoningBudgetMessage, setReasoningBudgetMessage] = useState("");
  const [flashAttn, setFlashAttn] = useState("");
  const [timeoutSeconds, setTimeoutSeconds] = useState("");
  const [cpuThreads, setCpuThreads] = useState("");
  const [cpuThreadsBatch, setCpuThreadsBatch] = useState("");

  // "" = untargeted (an event, any node). A node id = desired state owned by
  // that node.
  const [nodeId, setNodeId] = useState("");
  // Ask the platform to rank the nodes by fit and pick. With replicas > 1 it
  // spreads them over distinct nodes, which is the reason to want it.
  const [autoPlace, setAutoPlace] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trigger, setTrigger] = useState<TriggerResponse | null>(null);
  // Outcome of a deploy that recorded desired state instead of firing an event:
  // there is no stream, so the server's own sentence is the whole result.
  const [ack, setAck] = useState<string | null>(null);

  // Live port view — only polled while the Advanced panel is open (and Deploy is
  // the active, visible section), so a collapsed panel costs nothing.
  const ports = usePolling<PortsViewData>(getPorts, POLL_MS, active && showAdvanced);
  const portsData = ports.data;

  // Prefill the field from the recommended port until the operator types — never
  // clobber their edit.
  // The recommendation describes the api host's records, so it is not
  // prefilled for a deploy aimed at another node.
  useEffect(() => {
    if (!portDirty && !nodeId && portsData?.recommended_next != null) {
      setPort(String(portsData.recommended_next));
    } else if (!portDirty && nodeId) {
      setPort("");
    }
  }, [portsData?.recommended_next, portDirty, nodeId]);

  const usedPorts = nodeId
    ? (portsData?.by_node?.[nodeId] ?? []).map((row) => row.port)
    : (portsData?.used ?? []);
  const portConflict =
    portDirty && port.trim() !== "" && usedPorts.includes(Number(port));

  const models = store.data ?? [];
  const selectedEntry = useMemo(
    () => models.find((m) => m.name === selected) ?? null,
    [models, selected],
  );
  // Snapshot backends are implied by the store family: an explicit runtime
  // route would lose the snapshot path and family-specific launch contract.
  const snapshotBackends = ["encoder", "transformers", "multi_vector", "dense_embedding"];
  const entryBackends = selectedEntry?.available_backends ?? [];
  const backends = entryBackends.filter((b) => !snapshotBackends.includes(b));
  const isSnapshotEntry = entryBackends.some((b) => snapshotBackends.includes(b));
  // Parallel slots is a llama.cpp-only launch flag: Auto resolves to
  // llama.cpp for GGUF store models, and an explicit runtime pick must be
  // "llamacpp" — never vllm/ollama/remote, where the flag is meaningless.
  const showNParallel = !isSnapshotEntry && (runtime === "" || runtime === "llamacpp");

  // Candidate target nodes for the SELECTED model, from its own blob presence.
  // Deliberately not a fleet listing: the catalog is global and the blob store
  // is node-local, so "which nodes could serve this" is a per-model question
  // and the answer is already in the store entry. One node — or a backend that
  // reports no presence at all — collapses the control away, which is how
  // single-machine mode stays exactly as it was.
  const nodeTargets = useMemo(() => {
    const presence = selectedEntry?.nodes;
    if (!presence) return null;
    const rows = [
      ...presence.present.map((id) => ({ id, state: "present" as const })),
      ...presence.unreported.map((id) => ({ id, state: "unreported" as const })),
      ...presence.missing.map((id) => ({ id, state: "missing" as const })),
    ];
    return rows.length > 1 ? rows : null;
  }, [selectedEntry]);

  // Node health from /nodes: the server refuses a drained or silent target
  // with a 409, so those are disabled here with the reason.
  const fleet = usePolling<FleetView>(getFleet, POLL_MS, active && nodeTargets !== null);
  const nodeBlockers = useMemo(() => {
    const blockers = new Map<string, string>();
    for (const node of fleet.data?.nodes ?? []) {
      if (node.drain_state === "drained" || node.drain_state === "draining" || node.drained_at) {
        blockers.set(node.node_id, node.drain_state === "draining" ? "draining" : "drained");
      } else if (node.reporting === false && !node.never_reported) {
        blockers.set(node.node_id, "stopped reporting");
      }
    }
    return blockers;
  }, [fleet.data]);

  function pick(modelName: string) {
    setSelected(modelName);
    setRuntime(""); // reset to auto when the model changes
    // Presence is per-model, so a node that could serve the old pick may not
    // hold the new one — carrying the target over would submit a deploy the
    // server refuses.
    setNodeId("");
    setAutoPlace(false);
    setError(null);
    setAck(null);
  }

  async function onDeploy(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setTrigger(null);
    setAck(null);
    if (!selected) {
      setError("Select a model to deploy.");
      return;
    }
    const replicaCount = runtime === "" && replicas.trim() ? Number(replicas) : 1;
    if (replicaCount > 1 && (name.trim() || (portDirty && port.trim()))) {
      // Mirrors the server's 422: N instances are auto-named on auto ports.
      setError(
        "Replicas auto-name each instance on auto-allocated ports — clear the deployment name and port override to deploy replicas.",
      );
      return;
    }
    // Deliberately NOT applied to auto-placement: spreading replicas over
    // distinct nodes is the whole reason to ask for it.
    if (nodeId && !autoPlace && replicaCount > 1) {
      // Mirrors the server's 422: a target names ONE node, and each replica
      // needs a distinct placement.
      setError(
        "A target node names one node, so it cannot be combined with replicas > 1 — issue one targeted deploy per node instead.",
      );
      return;
    }
    setSubmitting(true);
    try {
      const payload = {
        model: selected,
        ...(runtime ? { runtime } : {}),
        ...(name.trim() ? { name: name.trim() } : {}),
        // Only send a port when the operator explicitly overrode the prefill; an
        // untouched recommendation is sent as NO port so the worker allocates
        // authoritatively (and the page-load-race stale value never ships).
        ...(portDirty && port.trim() ? { port: Number(port) } : {}),
        ...(contextLength.trim() ? { context_length: Number(contextLength) } : {}),
        ...(maxTokens.trim() ? { max_tokens: Number(maxTokens) } : {}),
        ...(replicaCount > 1 ? { replicas: replicaCount } : {}),
        ...(autoPlace ? { auto_place: true } : nodeId ? { node_id: nodeId } : {}),
        ...(showNParallel && Number(nParallel) > 1 ? { n_parallel: Number(nParallel) } : {}),
        ...(showNParallel && batchSize.trim() ? { batch_size: Number(batchSize) } : {}),
        ...(showNParallel && ubatchSize.trim() ? { ubatch_size: Number(ubatchSize) } : {}),
        ...(showNParallel && numa ? { numa } : {}),
        ...(showNParallel && cacheReuse.trim() ? { cache_reuse: Number(cacheReuse) } : {}),
        ...(showNParallel && chatTemplateFile.trim() ? { chat_template_file: chatTemplateFile.trim() } : {}),
        ...(showNParallel && cacheTypeK ? { cache_type_k: cacheTypeK } : {}),
        ...(showNParallel && cacheTypeV ? { cache_type_v: cacheTypeV } : {}),
        ...(showNParallel && reasoningBudget.trim() ? { reasoning_budget: Number(reasoningBudget) } : {}),
        ...(showNParallel && reasoningBudget.trim() && reasoningBudgetMessage.trim()
          ? { reasoning_budget_message: reasoningBudgetMessage.trim() }
          : {}),
        ...(showNParallel && flashAttn ? { flash_attn: flashAttn } : {}),
        ...(timeoutSeconds.trim() ? { timeout_seconds: Number(timeoutSeconds) } : {}),
        ...(showNParallel && cpuThreads.trim() ? { cpu_threads: Number(cpuThreads) } : {}),
        ...(showNParallel && cpuThreadsBatch.trim() ? { cpu_threads_batch: Number(cpuThreadsBatch) } : {}),
      };
      const res = await deployModel(payload);
      if (res.channel === null) {
        // Recorded as desired state: no event, no stream. Mounting the progress
        // panel here would sit on "Connecting to live updates…" for good, so
        // the server's own sentence is the result.
        setAck(res.detail);
      } else {
        setTrigger(res);
      }
      toast({
        title: res.channel === null ? "Deployment recorded" : "Deployment started",
        description: `${selected}${runtime ? ` · ${runtime}` : ""}${nodeId ? ` → ${nodeId}` : ""}`,
        tone: "success",
      });
      onDeployed();
    } catch (err) {
      const msg = toUserMessage(err, {
        unavailable: "Deploying isn't available on this server.",
        fallback: "Deploy failed.",
      });
      setError(msg);
      toast({ title: "Deploy failed", description: msg, tone: "error" });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Card
      icon={<Rocket className="h-5 w-5" />}
      title="Deploy a model"
      subtitle="Pick a model from the store, choose a runtime, and serve it."
      actions={
        <LiveIndicator
          live={store.live}
          refreshing={store.refreshing}
          lastUpdated={store.lastUpdated}
          onRefresh={store.refresh}
        />
      }
    >
      <form onSubmit={onDeploy} className="space-y-5">
        {/* Model picker */}
        <div>
          <p className="mb-1.5 flex items-center gap-1 text-xs font-medium text-foreground">
            Model <span className="text-rose-500">*</span>
          </p>
          <ModelPicker
            store={store}
            selected={selected}
            onSelect={pick}
          />
        </div>

        {/* Runtime picker — scoped to the selected model's backends */}
        {selected && (
          <div className="animate-fade-in">
            <p className="mb-1.5 text-xs font-medium text-foreground"><T>Runtime</T></p>
            <div
              role="radiogroup"
              aria-label="Runtime"
              className="flex flex-wrap gap-2"
            >
              <RuntimeChip
                label="Auto"
                hint="store-entry deploy"
                checked={runtime === ""}
                onClick={() => setRuntime("")}
              />
              {backends.map((b) => (
                <RuntimeChip
                  key={b}
                  label={b}
                  checked={runtime === b}
                  onClick={() => setRuntime(b)}
                />
              ))}
            </div>
            <p className="mt-1.5 text-xs text-muted-foreground">
              {isSnapshotEntry
                ? "Snapshot checkpoint — served by its native runtime automatically (Auto)."
                : backends.length > 0
                  ? "Backends compatible with this model, from its store entry."
                  : "This model lists no explicit backends — Auto lets the server choose."}
            </p>
          </div>
        )}

        {/* Target node — only rendered when the fleet offers a choice */}
        {selected && nodeTargets && (
          <div className="animate-fade-in">
            <Field
              label="Target node"
              hint={
                nodeId
                  ? "Recorded as desired state owned by that node. It converges on its next reconcile cycle, so there is no live progress to watch — and the deployment survives a restart."
                  : "Untargeted: delivered as an event to whichever node picks it up. Pick a node to make the deployment addressable."
              }
            >
              <Select
                aria-label="Target node"
                value={nodeId}
                onChange={(e) => setNodeId(e.target.value)}
                disabled={autoPlace}
              >
                <option value="">Any node (untargeted)</option>
                {nodeTargets.map((target) => (
                  <option
                    key={target.id}
                    value={target.id}
                    // The server refuses a node that reported its store without
                    // this model in it. A node that has NOT reported is allowed
                    // — unknown is not absent — so it stays selectable.
                    disabled={target.state === "missing" || nodeBlockers.has(target.id)}
                  >
                    {target.id}
                    {nodeBlockers.has(target.id)
                      ? ` — ${nodeBlockers.get(target.id)}`
                      : target.state === "missing"
                        ? " — blob not seeded here"
                        : target.state === "unreported"
                          ? " — store not reported yet"
                          : ""}
                  </option>
                ))}
              </Select>
            </Field>
            {nodeTargets.some((target) => target.state === "missing") && (
              <p className="mt-1.5 text-xs text-muted-foreground">
                Not on{" "}
                {nodeTargets
                  .filter((target) => target.state === "missing")
                  .map((target) => target.id)
                  .join(", ")}
                : add it there with Add model, Download onto that node.
              </p>
            )}
            <div className="mt-2">
              <Checkbox
                checked={autoPlace}
                onChange={(e) => setAutoPlace(e.target.checked)}
                label="Let the platform choose"
                hint={
                  Number(replicas) > 1
                    ? "Ranks the nodes by what actually fits and spreads the replicas over distinct nodes. A partial spread is refused rather than stacking two on one machine."
                    : "Ranks the nodes by what actually fits — skipping any that is drained, silent, or missing this model's blob — and records the deploy on the best one."
                }
              />
            </div>
            <p className="mt-1.5 flex items-start gap-1.5 text-xs text-muted-foreground">
              <Network className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <T>
                A node is listed as unavailable when it has reported its store
                without this model — seed the model there first.
              </T>
            </p>
          </div>
        )}

        {/* Advanced */}
        <div>
          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground transition hover:text-foreground"
          >
            {showAdvanced ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <T>Advanced options</T>
          </button>
          {showAdvanced && (
            <div className="mt-3 animate-fade-in space-y-4">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Field label="Deployment name" hint="Optional alias.">
                  <TextInput
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="(model name)"
                  />
                </Field>
                <Field
                  label="Port"
                  hint={
                    portDirty
                      ? "Sent as an explicit override."
                      : "Auto-allocated at deploy time (prefilled with the recommended port)."
                  }
                >
                  <TextInput
                    type="number"
                    value={port}
                    onChange={(e) => {
                      setPort(e.target.value);
                      setPortDirty(true);
                    }}
                    placeholder={
                      portsData?.recommended_next != null
                        ? String(portsData.recommended_next)
                        : "auto"
                    }
                  />
                  {portConflict && (
                    <p className="mt-1 flex items-center gap-1 text-xs text-amber-600 dark:text-amber-400">
                      <AlertCircle className="h-3.5 w-3.5" />
                      Port {port} is already in use — the deploy will fail on bind.
                    </p>
                  )}
                </Field>
                <Field label="Context length">
                  <TextInput
                    type="number"
                    value={contextLength}
                    onChange={(e) => setContextLength(e.target.value)}
                    placeholder="8192"
                  />
                </Field>
                <Field
                  label="Request timeout (s)"
                  hint="Per-request generation timeout. Blank = family default (180s). Must stay below your client's own timeout."
                >
                  <TextInput type="number" min={1} value={timeoutSeconds} onChange={(e) => setTimeoutSeconds(e.target.value)} placeholder="180" aria-label="Request timeout (s)" />
                </Field>
                <Field
                  label="Default max output tokens"
                  hint="Optional. Agents inherit this unless they or a request override it."
                >
                  <TextInput
                    type="number"
                    min={1}
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(e.target.value)}
                    placeholder="family default"
                  />
                </Field>
                {runtime === "" && (
                  <Field
                    label="Replicas"
                    hint="Target instances of this model, load-balanced behind one id. Each uses an auto port; RAM is checked for all of them."
                  >
                    <TextInput
                      aria-label="Replicas"
                      type="number"
                      min={1}
                      max={16}
                      value={replicas}
                      onChange={(e) => setReplicas(e.target.value)}
                      placeholder="1"
                    />
                  </Field>
                )}
                {showNParallel && (
                  <Field
                    label="Parallel slots"
                    hint="N parallel request slots — context is divided per-slot, so this multiplies total KV RAM by N."
                  >
                    <TextInput
                      type="number"
                      min={1}
                      max={32}
                      value={nParallel}
                      onChange={(e) => setNParallel(e.target.value)}
                      placeholder="1"
                      aria-label="Parallel slots"
                    />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Batch size" hint="--batch-size (logical prefill batch).">
                    <TextInput
                      type="number"
                      min={1}
                      value={batchSize}
                      onChange={(e) => setBatchSize(e.target.value)}
                      placeholder="2048"
                      aria-label="Batch size"
                    />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Micro-batch size" hint="--ubatch-size (physical batch).">
                    <TextInput
                      type="number"
                      min={1}
                      value={ubatchSize}
                      onChange={(e) => setUbatchSize(e.target.value)}
                      placeholder="512"
                      aria-label="Micro-batch size"
                    />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="NUMA strategy" hint="--numa. Multi-socket CPU boxes only.">
                    <Select value={numa} onChange={(e) => setNuma(e.target.value)} aria-label="NUMA strategy">
                      <option value="">default</option>
                      <option value="distribute">distribute</option>
                      <option value="isolate">isolate</option>
                      <option value="numactl">numactl</option>
                    </Select>
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Cache reuse" hint="--cache-reuse: min token span to reuse from the KV prefix.">
                    <TextInput type="number" min={1} value={cacheReuse} onChange={(e) => setCacheReuse(e.target.value)} placeholder="off" aria-label="Cache reuse" />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Chat template file" hint="Jinja file path inside the serving container; overrides the GGUF template.">
                    <TextInput value={chatTemplateFile} onChange={(e) => setChatTemplateFile(e.target.value)} placeholder="(embedded template)" aria-label="Chat template file" />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="KV cache type (K)" hint="Quantized KV cache; non-f16 auto-enables --flash-attn.">
                    <Select value={cacheTypeK} onChange={(e) => setCacheTypeK(e.target.value)} aria-label="KV cache type (K)">
                      <option value="">f16 (default)</option>
                      {LLAMACPP_CACHE_TYPES.map((c) => <option key={c} value={c}>{c}</option>)}
                    </Select>
                  </Field>
                )}
                {showNParallel && (
                  <Field label="KV cache type (V)" hint="Same tradeoff as K.">
                    <Select value={cacheTypeV} onChange={(e) => setCacheTypeV(e.target.value)} aria-label="KV cache type (V)">
                      <option value="">f16 (default)</option>
                      {LLAMACPP_CACHE_TYPES.map((c) => <option key={c} value={c}>{c}</option>)}
                    </Select>
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Reasoning budget" hint="--reasoning-budget: max thinking tokens. -1 unbounded, 0 disables thinking.">
                    <TextInput type="number" min={-1} value={reasoningBudget} onChange={(e) => setReasoningBudget(e.target.value)} placeholder="unbounded" aria-label="Reasoning budget" />
                  </Field>
                )}
                {showNParallel && reasoningBudget.trim() && (
                  <Field label="Reasoning budget message" hint="Injected before the end-of-thinking tag on cutoff.">
                    <TextInput value={reasoningBudgetMessage} onChange={(e) => setReasoningBudgetMessage(e.target.value)} placeholder="(none)" aria-label="Reasoning budget message" />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Flash attention" hint="--flash-attn. Fused attention kernel; lower memory traffic.">
                    <Select value={flashAttn} onChange={(e) => setFlashAttn(e.target.value)} aria-label="Flash attention">
                      <option value="">default</option>
                      <option value="on">on</option>
                      <option value="off">off</option>
                      <option value="auto">auto</option>
                    </Select>
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Threads" hint="--threads for generation. Blank = llama-server default.">
                    <TextInput type="number" min={1} value={cpuThreads} onChange={(e) => setCpuThreads(e.target.value)} placeholder="auto" aria-label="Threads" />
                  </Field>
                )}
                {showNParallel && (
                  <Field label="Batch threads" hint="--threads-batch for prefill. Blank = same as threads.">
                    <TextInput type="number" min={1} value={cpuThreadsBatch} onChange={(e) => setCpuThreadsBatch(e.target.value)} placeholder="auto" aria-label="Batch threads" />
                  </Field>
                )}
              </div>

              <PortsAdmin ports={ports} />
            </div>
          )}
        </div>

        {error && <Alert tone="err">{error}</Alert>}

        <Button type="submit" loading={submitting} disabled={!selected}>
          <Rocket className="h-4 w-4" />
          {submitting ? "Deploying…" : "Deploy model"}
        </Button>
      </form>

      {ack && (
        <div className="mt-5 border-t border-border pt-5">
          <Alert tone="info">{ack}</Alert>
        </div>
      )}

      {trigger && (
        <div className="mt-5 border-t border-border pt-5">
          <ResultPanel trigger={trigger} noun="deployment" />
        </div>
      )}
    </Card>
  );
}

function ModelPicker({
  store,
  selected,
  onSelect,
}: {
  store: ReturnType<typeof usePolling<StoreEntry[]>>;
  selected: string | null;
  onSelect: (name: string) => void;
}) {
  if (store.loading && !store.data) {
    return (
      <div className="space-y-2">
        {Array.from({ length: 3 }).map((_, i) => (
          <Skeleton key={i} className="h-14 w-full" />
        ))}
      </div>
    );
  }
  if (store.error && !store.data) {
    // 501 = catalog not enabled; 404 = route missing on this build.
    return <ComingSoon error={store.error} />;
  }
  const models = store.data ?? [];
  if (models.length === 0) {
    return (
      <EmptyState
        icon={<Boxes className="h-5 w-5" />}
        title="No models in the store yet"
        description="Add one via the Add model button — it'll show up here automatically."
      />
    );
  }

  return (
    <div
      role="radiogroup"
      aria-label="Model"
      className="scroll-thin max-h-72 space-y-2 overflow-auto pr-1"
    >
      {models.map((m) => {
        const isSel = m.name === selected;
        return (
          <button
            key={m.name}
            type="button"
            role="radio"
            aria-checked={isSel}
            onClick={() => onSelect(m.name)}
            className={cn(
              "flex w-full items-start justify-between gap-3 rounded-md border p-3 text-left transition",
              isSel
                ? "border-accent bg-accent/5 ring-1 ring-accent/40"
                : "border-border bg-background hover:border-accent/40 hover:bg-muted/40",
            )}
          >
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="truncate text-sm font-medium text-foreground">{m.name}</span>
                {m.vision && (
                  <Badge tone="info">
                    <Eye className="h-3 w-3" /> vision
                  </Badge>
                )}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
                {m.family && (
                  <span className="inline-flex items-center gap-1">
                    <Cpu className="h-3 w-3" /> {m.family}
                  </span>
                )}
                <span>{formatBytes(m.size_bytes)}</span>
                {(m.available_backends ?? []).length > 0 && (
                  <span className="truncate">{(m.available_backends ?? []).join(", ")}</span>
                )}
              </div>
            </div>
            <span
              className={cn(
                "mt-0.5 grid h-4 w-4 shrink-0 place-items-center rounded-full border",
                isSel ? "border-accent" : "border-border",
              )}
            >
              {isSel && <span className="h-2 w-2 rounded-full bg-accent" />}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function RuntimeChip({
  label,
  hint,
  checked,
  onClick,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={checked}
      onClick={onClick}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm transition",
        checked
          ? "border-accent bg-accent/10 text-accent"
          : "border-border bg-background text-muted-foreground hover:text-foreground",
      )}
    >
      {label}
      {hint && <span className="text-xs opacity-70">· {hint}</span>}
    </button>
  );
}
