"""Background reconciler for the single-replica ``serving`` service (PR-1).

Periodically observes every deployment record, repairs what should be running
(gated — never a respawn storm), and publishes the observed state to the
Postgres ``model_placement`` surface the Studio reads. Kills the "a dead
llama-server still shows ready" staleness at its root: nothing else in the
codebase re-observes a deployment after it reaches READY.

Placement in the topology (design doc §0.1/P1): this runs ONLY inside the
dedicated single-replica ``serving`` compose service — the one process that
holds the ``subprocess.Popen`` handles — against the SAME shared
``PersistentSupervisor`` the lifecycle handlers use. It must never run on a
scaled ``worker`` replica: N reconcilers would clobber ``deployments.json``
and mis-probe the round-robin advertise host. ``worker.py`` enforces this by
starting it only for ``DOCIE_WORKER_ROLE=serving``.

Concurrency (fix #4): a whole observation pass runs under the supervisor's
thread lock (the same lock every handler mutation takes), off the event loop
via ``asyncio.to_thread`` so health probes and ``fsync`` never stall the
Inngest Connect heartbeats. Publishing to Postgres happens OUTSIDE the lock —
observations are immutable snapshots, and a slow DB must not block handlers.

What a cycle does per record (design doc §1):

* Liveness by HEALTH, not pid: pid presence is a hint; ``phase=hot`` /
  ``health_ok=true`` are published only on a real ``/health`` pass. A
  PID-reuse guard (``create_time`` mismatch, ``NoSuchProcess`` => dead) keeps
  a recycled pid from impersonating a runtime.
* Fast death for READY vs slow-load tolerance for STARTING: a crashed or hung
  previously-READY runtime is declared failed within ``ready_miss_threshold``
  misses (2-3), while a cold-loading GGUF keeps the deploy path's generous
  ``health_failure_threshold=60`` and is never killed here.
* Gated restart — the sharp edge of naive ``reconcile_all()``: a dead
  ``desired=RUNNING`` deployment is respawned only when (a) restart budget
  remains AND (b) a live fit-check passes, so a model that OOMs on load can
  not crash->respawn->OOM in a tight loop.
* Folds the per-deployment recency sidecars (written by the scaled workers)
  into ``DeploymentRecord.last_served`` — the PR-4 LRU/idle input.
* Publishes the observed row (phase/pid/create_time/rss/health/last_error;
  ``endpoint=""`` whenever not live) best-effort: with no DATABASE_URL the
  cycle still repairs and ``_save()``s ``deployments.json`` (which the api
  reads fresh per request), it just skips the Postgres publish.
* Measures inference throughput (tokens/sec + TTFT) once a deployment has been
  hot for a few consecutive cycles, and publishes it alongside the observation.
  MEASURED, never predicted: a tok/s guessed from the CPU model name would be
  a confident fabrication (memory bandwidth, cgroup CPU quota, co-resident
  runtimes and the served quantization all move it by multiples), so an
  un-probed deployment publishes nothing at all. See ``serving.throughput``;
  the probe runs OUTSIDE the supervisor lock, exactly like the port repairs.
* Publishes the ``serving_node`` resource snapshot (PR-2): the
  ``ResourceTracker`` folds this cycle's observations (steady-state footprint
  calibration, live-RSS sum) and reads node total/free RAM cgroup-v2-first,
  then the snapshot is upserted as the single ``serving_node`` row — same
  best-effort no-DB degradation as the observed rows.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docie_bench.serving import recency
from docie_bench.serving.lifecycle import assess_fit
from docie_bench.serving.resources import (
    FootprintStore,
    NodeSnapshot,
    ResourceTracker,
    process_rss,
    publish_snapshot_via_catalog,
    read_node_memory,
)
from docie_bench.serving.runtime import LifecycleState, RuntimeKind
from docie_bench.serving.supervisor import (
    Activation,
    DeploymentRecord,
    DesiredState,
    PersistentSupervisor,
    RestartPolicy,
    _default_create_time,
)
from docie_bench.serving.throughput import (
    SOURCE_NOT_APPLICABLE,
    ProbeRequest,
    ThroughputSample,
    ThroughputStore,
    probe_applicability,
    probe_deployment,
)
from docie_bench.telemetry import DEPLOYMENT_HEALTHY, DEPLOYMENT_PHASE

logger = logging.getLogger(__name__)

# Every phase ObservedDeployment.phase can carry (see its docstring). Exporting
# the full fixed set each cycle -- not just the observed one -- keeps a
# deployment's OTHER phase series at 0 instead of stuck at its last nonzero
# value forever after a transition (a Gauge never clears a label combo nobody
# re-sets), which would otherwise let a stale "loading=1" outlive an actual
# recovery to "hot".
_DEPLOYMENT_PHASES = ("hot", "loading", "cold", "evicted", "failed")


def _export_deployment_metrics(observations: list[ObservedDeployment]) -> None:
    for observation in observations:
        DEPLOYMENT_HEALTHY.labels(observation.name).set(1.0 if observation.health_ok else 0.0)
        for phase in _DEPLOYMENT_PHASES:
            DEPLOYMENT_PHASE.labels(observation.name, phase).set(
                1.0 if phase == observation.phase else 0.0
            )

# create_time is stable for the lifetime of a process; allow a small slack for
# float rounding across psutil reads.
_CREATE_TIME_TOLERANCE_S = 1.0

# Stderr signatures of a port bind collision, as captured into ``last_error``
# by the supervisor's log tail (llama-server / uvicorn / raw OS strings).
_BIND_COLLISION_MARKERS = ("address already in use", "couldn't bind", "failed to bind")
# Minimum spacing between reallocating repairs of the same deployment, so a
# port-range exhaustion cannot turn into a tight redeploy loop.
_REPAIR_RETRY_S = 60.0

# Minimum spacing between throughput probes of the same deployment. A probe
# that fails (or measures nothing usable) writes no sidecar on purpose — this
# is what stops the retry from becoming a per-cycle generation request against
# a runtime that is already unwell.
_PROBE_RETRY_S = 300.0

# Consecutive `hot` observations a deployment must accrue before it is probed.
# Same reason ``ResourceTracker`` waits before calibrating RSS: llama.cpp mmaps
# the GGUF and pages keep faulting in after /health starts passing, so the
# first hot cycles measure a cold cache. That pessimistic number would be
# persisted per MODEL PATH and inherited by every future redeploy, so the wait
# is not politeness — it is what keeps the stored measurement meaningful.
_PROBE_HOT_CYCLES = 6

# How many probes of one loaded runtime may come back with nothing usable
# before this deployment is left alone. An unmeasurable probe writes no
# sidecar, so without a cap the retry timer would re-fire forever — and some
# runtimes CANNOT ever answer: the transformers server reports usage counts of
# 0 by construction, so probing it is a 64-token generation every five minutes,
# on this node, producing nothing, indefinitely. The counter is cleared
# whenever the runtime is respawned or reloaded (see ``_forget``), so a genuine
# transient failure still gets a fresh set of attempts.
_PROBE_MAX_ATTEMPTS = 3


def _looks_like_bind_collision(record: DeploymentRecord) -> bool:
    error = (record.last_error or "").lower()
    return any(marker in error for marker in _BIND_COLLISION_MARKERS)

# RuntimeKind -> the "engine" label the placement rows/resolver key on.
_ENGINE_BY_RUNTIME: dict[RuntimeKind, str] = {
    RuntimeKind.LLAMACPP: "llama-server",
    RuntimeKind.OLLAMA: "ollama",
    RuntimeKind.VLLM: "vllm",
    RuntimeKind.REMOTE: "remote",
    RuntimeKind.ENCODER: "encoder",
    RuntimeKind.TRANSFORMERS: "transformers",
    RuntimeKind.MULTI_VECTOR: "multi_vector",
    RuntimeKind.DENSE_EMBEDDING: "dense_embedding",
}
# The inverse, for records rebuilt from a placement row on another node.
RUNTIME_BY_ENGINE: dict[str, str] = {
    engine: runtime.value for runtime, engine in _ENGINE_BY_RUNTIME.items()
}


def _catalog_last_served(names: list[str]) -> dict[str, float]:
    """Catalog ``last_served_at`` for ``names``; empty without a database."""
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        return ModelCatalog().last_served_for(names)
    except CatalogUnavailableError:
        return {}


def _forget_applied(name: str) -> None:
    """Drop ``name`` from what this node applied from desired state, so a
    deleted deployment is not recreated or re-removed by convergence."""
    from dataclasses import replace as _replace

    from docie_bench.serving.applied_state import read_applied_state, write_applied_state

    state = read_applied_state()
    if name not in state.names and name not in state.loads:
        return
    write_applied_state(
        _replace(
            state,
            names=frozenset(state.names - {name}),
            loads={k: v for k, v in state.loads.items() if k != name},
        )
    )


class ReconcilerSingletonError(RuntimeError):
    """Another live serving replica already holds the reconciler lease."""


@dataclass
class ReconcilerLease:
    """Advisory single-reconciler lease on the shared serving-state volume.

    ``deploy.replicas: 1`` in compose is advisory — ``--scale serving=2`` (or a
    copy-pasted override file) silently bypasses it, and N reconcilers on the
    shared volume are exactly the multi-writer clobber P1 designed out. This
    lease turns that misconfiguration into a loud refusal: every reconciler
    heartbeats ``<serving-home>/reconciler-lease.json`` (atomic single-key
    write, same pattern as the recency sidecars) each cycle, and a starting
    reconciler REFUSES to run when a fresh lease from a DIFFERENT instance
    exists. Advisory, not a distributed lock: a perfectly simultaneous double
    start can still race the first claim — the guard exists to catch the
    realistic "second replica joins an already-running fleet" case, not to be
    Paxos. ``--scale serving=N`` for N>1 remains forbidden regardless.
    """

    path: Path
    instance_id: str
    stale_after_s: float = 60.0
    clock: Callable[[], float] = field(default=time.time)

    def claim(self) -> None:
        """Take the lease or raise ``ReconcilerSingletonError`` if held live.

        A stale lease (older than ``stale_after_s`` — e.g. this same container
        restarted, or a crashed replica) is overwritten. A fresh lease from
        this same ``instance_id`` is simply re-claimed (idempotent restart).
        """
        holder = self._read()
        if holder is not None:
            other_instance, stamped_at = holder
            age = self.clock() - stamped_at
            if other_instance != self.instance_id and 0 <= age < self.stale_after_s:
                raise ReconcilerSingletonError(
                    f"another serving replica ({other_instance!r}) heartbeated the "
                    f"reconciler lease {age:.1f}s ago (< {self.stale_after_s:.0f}s): "
                    f"refusing to start a second reconciler. The serving service is "
                    f"single-replica by design — never `--scale serving=2`; scale "
                    f"back to 1 (or remove the stale replica) and restart."
                )
        self.refresh()

    def refresh(self) -> None:
        """Heartbeat the lease (best-effort, atomic; called every cycle)."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.tmp")
            temporary.write_text(
                json.dumps(
                    {"instance": self.instance_id, "timestamp": self.clock()},
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        except OSError:  # pragma: no cover - disk hiccup must not kill the loop
            logger.warning("could not heartbeat reconciler lease %s", self.path, exc_info=True)

    def release(self) -> None:
        """Drop the lease on clean shutdown iff it is still ours (best-effort)."""
        holder = self._read()
        if holder is not None and holder[0] == self.instance_id:
            with contextlib.suppress(OSError):
                self.path.unlink()

    def _read(self) -> tuple[str, float] | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return str(payload["instance"]), float(payload["timestamp"])
        except (OSError, ValueError, KeyError, TypeError):
            return None  # missing/corrupt lease reads as "unheld"


@dataclass(frozen=True)
class ObservedDeployment:
    """One immutable per-cycle observation, ready to publish."""

    name: str
    engine: str
    state: str  # LifecycleState value
    phase: str  # hot | loading | cold | evicted | failed
    endpoint: str  # "" whenever not live (never None: the column is NOT NULL)
    pid: int | None
    pid_create_time: float | None
    rss_bytes: int
    health_ok: bool
    last_error: str | None
    # Launch model reference (GGUF path) — the resource tracker's calibration
    # key, so a per-model footprint survives redeploys under new names.
    model: str = ""
    # When this observation was computed (under the supervisor lock). The
    # publisher passes it to ``publish_observed`` so a placement write that
    # landed AFTER this cycle's snapshot (e.g. a load marking the row ready)
    # is never clobbered by the older observation — the publish happens
    # outside the lock and can otherwise race fresher writers.
    observed_at: dt.datetime | None = None
    # Measured throughput, carried forward from the per-model-path sidecar
    # (serving.throughput). None means "not measured" — never 0. Nothing here
    # is ever predicted from the hardware: a deployment that has not been
    # probed publishes nothing at all.
    tokens_per_second: float | None = None
    ttft_ms: float | None = None
    throughput_measured_at: dt.datetime | None = None
    throughput_source: str | None = None
    # The real slot count observed via GET /slots (see HealthResult.slot_count)
    # -- None whenever not live or undetermined. Never carried forward from a
    # stale cycle: a deployment that stops being live publishes None here,
    # same policy as the throughput fields.
    slot_count: int | None = None
    # Launch settings + persisted tool-calls verdict: config, not liveness, so
    # published in every phase for readers without this node's file.
    tool_calls_supported: bool | None = None
    context_length: int | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    pinned: bool | None = None


def default_fit_check(
    record: DeploymentRecord,
    *,
    tracker: ResourceTracker | None = None,
    margin_fraction: float | None = None,
) -> tuple[bool, str]:
    """Restart fit gate, priced by the PR-2 resource tracker's numbers.

    ``predicted_footprint_for_model`` (on-disk weights + KV(ctx) + runtime
    overhead + mmproj for vision launches), lifted to the CALIBRATED working
    footprint ``max(observed_steady_rss, predicted)`` — the whole point of
    steady-state calibration is that a model measured to need more than its
    formula must be priced at the measurement, or the gate re-approves the
    exact OOM the budget exists to stop. Checked against the cgroup-aware node
    free RAM minus the SAME explicit safety margin the Sizing tab holds back
    (``serving_sizing_margin_fraction`` of total, default 10%) — without the
    margin the gate would re-approve loads right up to 100% of the node while
    the fit table honestly says "does not fit". Fail-open on anything
    unknowable (no model file, unmeasurable node): the gate exists to stop
    crash->OOM->respawn storms, not to block legitimate repairs on
    measurement hiccups.

    Same policy as the sizing engine, two honest mechanical differences
    (documented in ``serving.sizing``): this gate re-measures node memory LIVE
    at decision time — ``read_node_memory`` is the same reader the published
    snapshot comes from, so sizing sees this number one reconcile cycle later
    — and it stats the launch GGUF for weights (record-driven, DB-optional)
    where sizing prefers the store's recorded ``size_bytes`` of that same
    file.

    ``tracker`` supplies the calibration sidecars; the reconciler binds its
    own tracker here. Without one (direct/standalone calls) the default
    ``FootprintStore`` on the serving volume is consulted, so calibration is
    never silently ignored. ``margin_fraction=None`` reads the settings knob;
    pass an explicit fraction to override (tests, custom gates).

    PR-4 factored the shared policy into ``lifecycle.assess_fit`` so the
    load-on-demand path and this restart gate can never drift apart; this
    wrapper keeps the reconciler's ``(fits, reason)`` seam unchanged.
    """
    decision = assess_fit(
        record,
        footprints=tracker.footprints if tracker is not None else None,
        margin_fraction=margin_fraction,
        # Module-global on purpose: tests monkeypatch THIS module's
        # read_node_memory to script node RAM, and the delegation must honor it.
        memory_reader=read_node_memory,
    )
    return decision.fits, decision.reason


def _request_timeout(record: object) -> float | None:
    """A deployment's request timeout, or None when it declares none.

    Read defensively through the chain on purpose. The whole convergence step
    runs inside a ``try`` that logs and moves on, so an AttributeError here
    would not surface as a bug -- it would silently disable drain while the
    cycle kept reporting itself healthy. A timeout that cannot be read
    contributes the floor instead, which is the same thing an absent one does.
    """
    launch = getattr(getattr(record, "spec", None), "launch", None)
    timeout = getattr(launch, "timeout_seconds", None)
    return timeout if isinstance(timeout, (int, float)) else None


def _desired_apply_enabled() -> bool:
    """Whether this node may CARRY OUT a convergence plan (#534).

    Off by default. This is the only path in the serving role that can stop a
    model nobody asked it to stop, so it opts in explicitly rather than
    arriving with a deploy.
    """
    return os.getenv("DOCIE_SERVING_DESIRED_APPLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _publish_via_catalog(observations: list[ObservedDeployment]) -> None:
    """Default publisher: upsert the observed rows (best-effort, DB-optional)."""
    if not observations:
        return
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.node_identity import resolve_node_id

    try:
        catalog = ModelCatalog()
        # This process holds these runtimes' handles, so it is their owner.
        node_id = resolve_node_id()
        for observed in observations:
            catalog.publish_observed(
                observed.name,
                node_id=node_id,
                engine=observed.engine,
                state=observed.state,
                endpoint=observed.endpoint,
                phase=observed.phase,
                pid=observed.pid,
                pid_create_time=observed.pid_create_time,
                rss_bytes=observed.rss_bytes,
                health_ok=observed.health_ok,
                last_error=observed.last_error,
                probed_at=observed.observed_at,
                tokens_per_second=observed.tokens_per_second,
                ttft_ms=observed.ttft_ms,
                throughput_measured_at=observed.throughput_measured_at,
                throughput_source=observed.throughput_source,
                slot_count=observed.slot_count,
                tool_calls_supported=observed.tool_calls_supported,
                context_length=observed.context_length,
                max_tokens=observed.max_tokens,
                timeout_seconds=observed.timeout_seconds,
                pinned=observed.pinned,
            )
    except CatalogUnavailableError:
        logger.debug("no DATABASE_URL: observed state not published (repair-only cycle)")
    except Exception:  # noqa: BLE001 - a DB hiccup must never break the repair loop
        logger.warning("could not publish observed serving state", exc_info=True)


class ServingReconciler:
    """The in-``serving`` observation/repair loop (see module docstring)."""

    def __init__(
        self,
        supervisor: PersistentSupervisor,
        *,
        interval_s: float = 10.0,
        ready_miss_threshold: int = 3,
        fit_check: Callable[[DeploymentRecord], tuple[bool, str]] = default_fit_check,
        rss_reader: Callable[[int], int] = process_rss,
        create_time: Callable[[int], float | None] = _default_create_time,
        publisher: Callable[[list[ObservedDeployment]], None] = _publish_via_catalog,
        recency_home: Path | None = None,
        catalog_recency: Callable[[list[str]], dict[str, float]] | None = None,
        healthy_reset_threshold: int = 30,
        lease: ReconcilerLease | None = None,
        tracker: ResourceTracker | None = None,
        snapshot_publisher: Callable[[NodeSnapshot], None] = publish_snapshot_via_catalog,
        idle_ttl_s: float = 0.0,
        min_hot_s: float = 0.0,
        clock: Callable[[], float] = time.time,
        repair: Callable[[str], object] | None = None,
        deployer: Callable[[str, dict[str, Any]], object] | None = None,
        loader: Callable[[str], object] | None = None,
        throughput: ThroughputStore | None = None,
        probe: Callable[[ProbeRequest], ThroughputSample | None] = probe_deployment,
        probe_hot_cycles: int = _PROBE_HOT_CYCLES,
        seed_gc: Callable[[], object] | None = None,
        request_executor: Callable[[str, str, dict[str, Any]], object] | None = None,
        seed_gc_interval_s: float = 3600.0,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        if ready_miss_threshold < 1:
            raise ValueError("ready_miss_threshold must be positive")
        if healthy_reset_threshold < 1:
            raise ValueError("healthy_reset_threshold must be positive")
        if idle_ttl_s < 0:
            raise ValueError("idle_ttl_s must be non-negative (0 disables idle unload)")
        if min_hot_s < 0:
            raise ValueError("min_hot_s must be non-negative")
        if probe_hot_cycles < 1:
            raise ValueError("probe_hot_cycles must be positive")
        self.supervisor = supervisor
        self.interval_s = interval_s
        self.ready_miss_threshold = ready_miss_threshold
        self.healthy_reset_threshold = healthy_reset_threshold
        # PR-4 idle-TTL unload: a hot, unpinned deployment idle for longer than
        # idle_ttl_s is unloaded (record + port KEPT, activation=managed =>
        # phase=evicted, auto-reloadable). 0 disables. min_hot_s guards a
        # just-loaded deployment from immediate re-eviction; the clock is
        # injectable so tests can script time.
        self.idle_ttl_s = idle_ttl_s
        self.min_hot_s = min_hot_s
        self._clock = clock
        self._rss_reader = rss_reader
        self._create_time = create_time
        self._publisher = publisher
        self._recency_home = recency_home
        self._catalog_recency = catalog_recency or _catalog_last_served
        # False when this cycle could not read catalog recency: idle unload
        # then waits, since a remote caller's traffic may be invisible.
        self._recency_complete = True
        self._lease = lease
        # PR-2 resource tracker: node RAM snapshot + steady-state footprint
        # calibration each cycle. The default persists footprint sidecars
        # under the same serving home the recency fold reads, so tests that
        # redirect recency_home never write calibration into the real home.
        if tracker is None:
            tracker = ResourceTracker(footprints=FootprintStore(home=recency_home))
        self._tracker = tracker
        # The default fit gate must consume THIS reconciler's calibration
        # sidecars (max(calibrated, predicted)), not price restarts from the
        # raw prediction — bind the tracker in. An injected fit_check is used
        # verbatim (tests / custom gates).
        if fit_check is default_fit_check:
            self._fit_check: Callable[[DeploymentRecord], tuple[bool, str]] = (
                lambda record: default_fit_check(record, tracker=self._tracker)
            )
        else:
            self._fit_check = fit_check
        self._snapshot_publisher = snapshot_publisher
        # Reconciler-local memory: which deployments were observed READY (so a
        # later miss is a fast-death candidate, not a slow cold-load) and how
        # many consecutive misses each has accrued since. _was_ready is a CACHE,
        # not the authority: was-readiness is also derived from the persisted
        # record state (READY survives deployments.json reloads), so a serving
        # restart never resets death-detection for a hung runtime back to the
        # ~10-minute slow-load tolerance (see _was_previously_ready).
        self._was_ready: set[str] = set()
        self._misses: dict[str, int] = {}
        # Port-collision self-healing: the ControlPlane repair seam (redeploy
        # the SAME launch on a reallocated port). Without it a respawn always
        # reuses record.spec.launch.port — an orphan process holding that port
        # (e.g. a container restart that did not reap children) makes every
        # respawn EADDRINUSE until the budget is exhausted, and only a human
        # clicking Repair recovers. Repairs run OUTSIDE the observation lock
        # (they block on await_ready) and are throttled per deployment.
        self._repair = repair
        # Desired-state starts (#535). Injected like `repair` rather than built
        # here: launching a runtime is the deploy path (resolve a store entry,
        # allocate a port, block on readiness) and belongs to the control
        # plane, not the repair loop. Unset, the loop logs the starts it cannot
        # perform instead of silently dropping them.
        self._deployer = deployer
        # Restoring a drain's working set (#634). A DIFFERENT hook from
        # `deployer`, not a convenience: the records are already here, with
        # their ports and their launches, so the cold-start path is what this
        # needs -- idempotent, fit-gated, and able to evict for memory if the
        # machine came back smaller. A deploy would reallocate a port and
        # rebuild a launch that never went away.
        self._loader = loader
        # Seed-staging sweep (#664 B7): downloads land on this node's volume,
        # so this node reclaims them. Unset (tests, CLI) = no sweep.
        self._seed_gc = seed_gc
        self._request_executor = request_executor
        self._seed_gc_interval_s = seed_gc_interval_s
        self._seed_gc_last: float | None = None
        self._repairs_due: list[str] = []
        self._repair_last: dict[str, float] = {}
        # Measured throughput: one fixed generation probe per model path, run
        # OUTSIDE the observation lock (it blocks on HTTP) and against the
        # deployment's own endpoint — never through the gateway, whose recency
        # sidecars would make every probed deployment look permanently "just
        # served" and silently disable the idle-TTL unload. At most one probe
        # per cycle, throttled per deployment, and every failure is contained:
        # a probe can never change a deployment's phase or fail the cycle.
        if throughput is None:
            throughput = ThroughputStore(home=recency_home)
        self._throughput = throughput
        self._probe = probe
        self.probe_hot_cycles = probe_hot_cycles
        self._probes_due: list[ProbeRequest] = []
        self._probe_last: dict[str, float] = {}
        self._probe_attempts: dict[str, int] = {}
        self._hot_cycles: dict[str, int] = {}
        # Consecutive healthy cycles per deployment: after
        # ``healthy_reset_threshold`` of them the restart budget is forgiven
        # (reset to 0), so the budget bounds crash STORMS without becoming a
        # lifetime cap. Any miss or death zeroes the streak.
        self._healthy_streak: dict[str, int] = {}
        # Last published node snapshot, reused by the mid-plan liveness refresh
        # so a long desired-state start does not let this node's own evidence
        # go stale (see _heartbeat).
        self._last_snapshot: NodeSnapshot | None = None

    def claim_singleton(self) -> None:
        """Claim the singleton lease before starting the loop.

        Raises ``ReconcilerSingletonError`` when another live serving replica
        holds it (the caller must then NOT start this reconciler). No-op when
        no lease was configured (tests / embedded use).
        """
        if self._lease is not None:
            self._lease.claim()

    # ------------------------------------------------------------------ loop
    async def run_forever(self, *, stop_event: asyncio.Event | None = None) -> None:
        """Cycle until cancelled (or ``stop_event`` is set). Never raises."""
        logger.info(
            "serving reconciler started (interval=%.1fs, ready_miss_threshold=%d)",
            self.interval_s,
            self.ready_miss_threshold,
        )
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    # The cycle blocks (health probes + fsync) while holding the
                    # supervisor lock -> a worker thread, never the event loop.
                    await asyncio.to_thread(self.run_cycle)
                except Exception:  # noqa: BLE001 - one bad cycle must not kill the loop
                    logger.exception("serving reconcile cycle failed")
                if stop_event is None:
                    await asyncio.sleep(self.interval_s)
                else:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop_event.wait(), self.interval_s)
        finally:
            # Clean shutdown drops the singleton lease so a replacement replica
            # does not have to wait out stale_after_s (a crash leaves the lease
            # to expire naturally — that is the point of the staleness window).
            if self._lease is not None:
                self._lease.release()

    # ----------------------------------------------------------------- cycle
    def run_cycle(self) -> list[ObservedDeployment]:
        """One observation/repair pass; returns what was (or would be) published."""
        with self.supervisor.lock:
            observations = self._observe_locked()
        # Publish OUTSIDE the lock: observations are immutable snapshots and a
        # slow database must not block the lifecycle handlers.
        self._publisher(observations)
        _export_deployment_metrics(observations)
        # Resource snapshot (PR-2), also outside the lock: pure measurement
        # (cgroup/psutil reads + footprint sidecar writes). Best-effort — a
        # measurement hiccup must never mark the repair cycle failed.
        try:
            snapshot = self._tracker.observe_cycle(observations)
        except Exception:  # noqa: BLE001 - unmeasurable node != broken cycle
            logger.warning("resource snapshot failed this cycle", exc_info=True)
        else:
            # The publisher gets the same containment as the measurement: an
            # injected publisher that raises (or a non-CatalogUnavailable DB
            # driver surprise) must not abort the cycle tail — the lease
            # heartbeat below is what keeps a second replica refusing.
            self._last_snapshot = snapshot
            try:
                self._snapshot_publisher(snapshot)
            except Exception:  # noqa: BLE001 - publish hiccup != broken cycle
                logger.warning("node snapshot publish failed this cycle", exc_info=True)
        # Port-collision repairs queued during observation: run them here,
        # outside the lock (repair blocks on await_ready) and after the
        # publish so this cycle's honest "loading" phase is already visible.
        due, self._repairs_due = self._repairs_due, []
        for name in due:
            try:
                logger.warning(
                    "deployment %s: bind collision — redeploying on a reallocated port",
                    name,
                )
                self._repair(name)  # type: ignore[misc]  # queued only when set
            except Exception:  # noqa: BLE001 - a failed repair must not kill the loop
                logger.warning("port reallocation for %s failed", name, exc_info=True)
        # Throughput probes queued during observation: same discipline as the
        # repairs — outside the lock, after the publish, and fully contained.
        # The measurement lands in the sidecar and is published NEXT cycle, so
        # a slow probe never delays this cycle's honest liveness numbers.
        self._run_due_probes()
        # Desired-state convergence (#534/#535): read THIS node's rows, decide
        # whether the catalog is provably current for us, and act. Last in the
        # cycle and fully contained -- the observation and repair work above is
        # what keeps already-running models healthy, and must not be skipped
        # because a desired-state read failed.
        try:
            self._converge_desired_state()
        except Exception:  # noqa: BLE001 - convergence hiccup != broken cycle
            logger.warning("desired-state convergence failed this cycle", exc_info=True)
        self._maybe_gc_seed_leftovers()
        try:
            self._run_node_requests()
        except Exception:  # noqa: BLE001 - a request hiccup != broken cycle
            logger.warning("node requests failed this cycle", exc_info=True)
        # Heartbeat the singleton lease each completed cycle so a second
        # serving replica joining later sees a live holder and refuses.
        if self._lease is not None:
            self._lease.refresh()
        return observations


    def _run_node_requests(self) -> None:
        """Run this node's queued lifecycle requests (#590), recording each
        outcome. Verbs are idempotent, so a crash between running one and
        marking it done only re-runs it."""
        if self._request_executor is None:
            return
        from docie_bench.serving.catalog import (
            LONG_NODE_REQUEST_VERBS,
            CatalogUnavailableError,
            ModelCatalog,
        )
        from docie_bench.serving.node_identity import resolve_node_id

        catalog = ModelCatalog()
        try:
            pending = catalog.pending_node_requests(resolve_node_id())
        except CatalogUnavailableError:
            return
        for request in pending:
            name, verb = str(request["deployment"]), str(request["verb"])
            args = dict(request.get("args") or {})
            error: str | None = None
            try:
                if verb in LONG_NODE_REQUEST_VERBS:
                    # Started, not finished: the work records its own outcome.
                    args["request_id"] = str(request["id"])
                    catalog.start_node_request(str(request["id"]))
                    self._request_executor(verb, name, args)
                    continue
                self._request_executor(verb, name, args)
                if verb == "delete":
                    _forget_applied(name)
            except Exception as exc:  # noqa: BLE001 - reported on the request
                error = str(exc) or type(exc).__name__
                logger.warning("node request %s %s failed: %s", verb, name, error)
            catalog.finish_node_request(str(request["id"]), error=error)

    def _maybe_gc_seed_leftovers(self) -> None:
        """Run the seed-staging sweep on the first cycle, then once per interval."""
        if self._seed_gc is None:
            return
        now = self._clock()
        if self._seed_gc_last is not None and now - self._seed_gc_last < self._seed_gc_interval_s:
            return
        self._seed_gc_last = now
        try:
            summary = self._seed_gc()
        except Exception:  # noqa: BLE001 - a disk hiccup != broken cycle
            logger.warning("seed leftover sweep failed this cycle", exc_info=True)
            return
        logger.info("seed leftover sweep: %s", summary)

    # ------------------------------------------------- desired state (#534)
    def _converge_desired_state(self) -> object:
        """Converge this node on its own desired-state rows.

        Returns the decision, for tests and for the caller's logs.

        EXECUTION IS OPT-IN. With ``DOCIE_SERVING_DESIRED_APPLY`` unset the
        plan is computed and logged and nothing is carried out, because this is
        the one code path in the serving role that can stop a model an operator
        did not ask it to stop. A dry run lets desired state be written and the
        consequences read off the logs before anything acts on them.

        Inert by default in a second sense too: with no writer, every node sees
        generation ``None`` against an applied 0, which the decision table
        reads as "nothing written for this node yet" -- so an existing
        single-node stack is unaffected whether or not the flag is set.
        """
        from docie_bench.serving.applied_state import (
            AppliedState,
            read_applied_state,
            write_applied_state,
        )
        from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
        from docie_bench.serving.convergence import (
            ConvergeAction,
            decide_convergence,
            plan_convergence,
        )
        from docie_bench.serving.drain import (
            DrainPhase,
            drain_grace_seconds,
            drain_phase,
            parse_drained_at,
        )
        from docie_bench.serving.node_identity import resolve_node_id

        node_id = resolve_node_id()
        applied = read_applied_state()
        with self.supervisor.lock:
            # records() returns the live dict under the lock; copy the keys so
            # nothing outside the lock reads a mutating mapping.
            records = self.supervisor.records()
            local_names = set(records)
            # Which of them are MEANT to be running, which is the question a
            # drain's working set asks -- not which are READY. A model still
            # loading, or momentarily failed and being restarted, is part of
            # this node's working set and must come back after maintenance.
            running_names = {
                name
                for name, record in records.items()
                if getattr(getattr(record, "spec", None), "desired_state", None)
                == DesiredState.RUNNING
            }
            # How long a request on each deployment is allowed to take, which
            # is how long one admitted just before a drain could still be
            # running. Read here so the grace period and the name set come from
            # one consistent view.
            local_timeouts = [_request_timeout(record) for record in records.values()]

        snapshot: dict[str, object] | None = None
        try:
            snapshot = dict(ModelCatalog().desired_snapshot(node_id))
        except CatalogUnavailableError:
            pass
        except Exception:  # noqa: BLE001 - treated as unreachable, never as empty
            logger.debug("desired-state read failed", exc_info=True)

        generation = snapshot.get("generation") if snapshot else None
        decision = decide_convergence(
            catalog_reachable=snapshot is not None,
            node_row_present=bool(snapshot and snapshot.get("node_known")),
            catalog_generation=generation if isinstance(generation, int) else None,
            applied_generation=applied.generation,
            local_deployment_count=len(local_names),
        )

        if decision.action is not ConvergeAction.CONVERGE:
            if decision.should_alarm:
                logger.warning("desired state not converged: %s", decision.reason)
            else:
                logger.debug("desired state: %s", decision.reason)
            return decision

        rows = snapshot.get("deployments") if snapshot else []
        desired: dict[str, str] = {}
        specs: dict[str, dict[str, Any]] = {}
        load_requests: dict[str, str] = {}
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not row.get("name"):
                continue
            name = str(row["name"])
            desired[name] = str(row.get("desired_state") or "running")
            spec = row.get("spec")
            specs[name] = spec if isinstance(spec, dict) else {}
            request = specs[name].get("load_request")
            if request:
                load_requests[name] = str(request)
        # A declared drain overrides every desired row for this node: the
        # operator asked for the machine, not for its deployments to be
        # re-pointed. Handled INSIDE the CONVERGE branch so it rides the same
        # generation gate as a deletion does -- a drain read from the wrong
        # database can no more unload this node's working set than a lost row
        # can (see catalog.set_node_drain for why the flag bumps the
        # generation, and convergence.decide_convergence for what that buys).
        phase = drain_phase(
            drained_at=parse_drained_at(snapshot.get("drained_at") if snapshot else None),
            now=dt.datetime.now(dt.UTC),
            grace_s=drain_grace_seconds(local_timeouts),
        )
        if phase is not DrainPhase.ADMITTING:
            return self._converge_drain(
                phase,
                decision=decision,
                generation=generation,
                desired=desired,
                local_names=local_names,
                running_names=running_names,
                applied_loads=applied.loads,
            )

        # Admitting again, and a drain may have left a working set to put back.
        # BEFORE the plan, because a stopped record is "present locally" and so
        # produces no start: restoring is the drain's own inverse, not something
        # the name-based diff can express (#590).
        #
        # Its result gates the GENERATION WRITE and nothing else. Returning
        # early on a failed restore would be the same containment mistake
        # `_apply_plan` is built to avoid, one level up: a single model that
        # cannot load -- the machine came back smaller, its blob was cleaned --
        # would stop every stop, removal and targeted start on this node from
        # ever converging. It also livelocks the case where the deployment that
        # will not load was DELETED during the maintenance, since the removal
        # that would resolve it is computed below.
        restored = self._restore_drained(desired=desired)

        plan = plan_convergence(
            desired=desired,
            local_names=local_names,
            previously_applied=applied.names,
            load_requests=load_requests,
            applied_loads=applied.loads,
        )
        applied_now = AppliedState(
            generation=int(generation or 0),
            names=frozenset(desired),
            loads=load_requests,
        )
        if plan.is_empty:
            if restored:
                # Record the generation: the intent HAS been applied, and not
                # recording it would re-decide CONVERGE on every cycle forever.
                write_applied_state(applied_now)
            return decision

        if not _desired_apply_enabled():
            logger.warning(
                "desired-state plan NOT applied (set DOCIE_SERVING_DESIRED_APPLY=1 "
                "to enable): start=%s load=%s stop=%s remove=%s",
                plan.to_start,
                plan.to_load,
                plan.to_stop,
                plan.to_remove,
            )
            return decision

        logger.info(
            "converging on desired generation %s: start=%s load=%s stop=%s remove=%s",
            generation,
            plan.to_start,
            plan.to_load,
            plan.to_stop,
            plan.to_remove,
        )
        if self._apply_plan(plan, specs) and restored:
            write_applied_state(applied_now)
        else:
            # Leave the applied generation where it is, so the NEXT cycle
            # re-plans and retries. Recording it here would mean a single
            # transient failure -- a port briefly held, a GGUF on a slow disk
            # -- wedges the deployment until somebody writes desired state
            # again, because the generations would match and the decision
            # would be NOTHING forever. A reconciler that gives up after one
            # attempt is not reconciling.
            logger.warning(
                "desired generation %s only partly applied; retrying next cycle",
                generation,
            )
        return decision

    def _converge_drain(
        self,
        phase: object,
        *,
        decision: object,
        generation: object,
        desired: dict[str, str],
        local_names: set[str],
        running_names: set[str],
        applied_loads: Mapping[str, str],
    ) -> object:
        """Carry out a drain on this node: wait, then stop everything.

        Deliberately does NOT go through :func:`plan_convergence`. That
        function stops only what the catalog names, and a drain is about the
        MACHINE -- a node still running a deployment created directly with
        ``docie up`` has not reported empty, so the acceptance criterion is not
        met. The stop set here is every local deployment.

        The applied-state write is the subtle half. It records the ORIGINAL
        desired names, never the ones this drain stopped. ``AppliedState.names``
        is the removal whitelist: writing a locally-created deployment into it
        would make a later desired-row deletion eligible to remove a deployment
        the catalog was never told about, which is exactly the teardown that
        whitelist exists to prevent.

        The WORKING SET is recorded here for the same reason, from the other
        direction: a resume has to put back what this drain stopped, and after
        the stops nothing in the records says which ones those were (see
        :mod:`docie_bench.serving.drain_working_set`). ``running_names`` is
        taken BEFORE anything is stopped, so a deployment an operator had
        already turned off is not resurrected by maintenance.

        ``applied_loads`` is carried through unchanged: a load requested while
        drained has not been carried out, and the resume's plan has to see that.
        """
        from docie_bench.serving.applied_state import AppliedState, write_applied_state
        from docie_bench.serving.drain import DrainPhase
        from docie_bench.serving.drain_working_set import (
            read_drain_working_set,
            write_drain_working_set,
        )

        if phase is DrainPhase.DRAINING:
            # Routing already excludes this node centrally, so nothing is being
            # admitted; the runtimes stay up for whatever is still in flight.
            #
            # Returning WITHOUT recording the generation is what makes the
            # second half happen. Recording it would make the next cycle decide
            # NOTHING, and the node would sit in the grace period forever
            # without ever stopping anything.
            logger.info(
                "node is draining: %d deployment(s) kept up for in-flight "
                "requests; routing already excludes this node",
                len(local_names),
            )
            return decision

        if not local_names:
            # Already empty: the drain is satisfied, and recording the
            # generation stops the cycle re-deciding CONVERGE forever.
            write_applied_state(
                AppliedState(
                    generation=int(generation or 0),
                    names=frozenset(desired),
                    loads=applied_loads,
                )
            )
            return decision

        if not _desired_apply_enabled():
            # Same opt-in as any other convergence action. Worth logging loudly
            # rather than silently: the operator asked for an empty node and
            # the central half (routing exclusion) already happened, so the
            # node looks drained from the outside while still holding its RAM.
            logger.warning(
                "node is drained and %d deployment(s) would be stopped, but "
                "desired-state apply is off (set DOCIE_SERVING_DESIRED_APPLY=1); "
                "routing already excludes this node, so it is out of the "
                "rotation but has not released memory: %s",
                len(local_names),
                ", ".join(sorted(local_names)),
            )
            return decision

        logger.info(
            "node drained: stopping %d deployment(s): %s",
            len(local_names),
            ", ".join(sorted(local_names)),
        )
        # Written BEFORE the stops: a container killed mid-drain must still
        # know what to restore, and recording a deployment that then failed to
        # stop costs nothing -- restoring an already-running one is a no-op.
        #
        # Unioned with any set still pending, so a drain landing on top of an
        # unfinished restore carries that work forward instead of dropping it.
        # Those names are stopped right now, so they are not in `running_names`
        # and would otherwise be lost by this drain.
        write_drain_working_set(frozenset(running_names) | read_drain_working_set())
        ok = True
        for name in sorted(local_names):
            try:
                self.supervisor.stop(name)
            except Exception:  # noqa: BLE001 - one failure must not stall the rest
                logger.warning("drain stop of %s failed", name, exc_info=True)
                ok = False
            self._heartbeat()
        if ok:
            write_applied_state(
                AppliedState(
                    generation=int(generation or 0),
                    names=frozenset(desired),
                    loads=applied_loads,
                )
            )
        else:
            logger.warning("drain only partly applied; retrying next cycle")
        return decision

    def _restore_drained(self, *, desired: dict[str, str]) -> bool:
        """Put back what a drain stopped, now that this node admits again.

        Returns whether there is nothing left pending -- True when the working
        set was empty, and True when every name in it was restored or dropped
        for a reason. The caller records the applied generation only on True,
        so a load that failed is retried next cycle rather than being forgotten
        the moment the generations match.

        WHY THIS IS NOT A CONVERGENCE ACTION. ``plan_convergence`` derives
        starts from names ABSENT locally, and a drain leaves its records
        present and stopped -- so a desired row saying ``running`` against a
        stopped record produces an empty plan, and the resume endpoint's claim
        that "its reconciler restores the deployments it stopped" was not true
        of any code. Expressing it in the plan needs the diff to carry record
        STATE rather than names, which is #590 and a wider change; the drain's
        own inverse needs neither.

        Three reasons a name is dropped rather than restored, each the
        operator's intent rather than a failure:

        * it is no longer local -- the deployment was removed while the node
          was out, so there is nothing to start;
        * its desired row now says ``stopped`` -- somebody unloaded it
          centrally during the maintenance, which is a later instruction than
          the drain;
        * no loader is wired, which cannot restore anything and is reported as
          not done so that wiring one later retries.

        A False return holds the generation write ONLY. The caller carries on
        with the rest of the plan, because a model that will not load must not
        stop this node converging on anything else.
        """
        from docie_bench.serving.drain_working_set import (
            clear_drain_working_set,
            read_drain_working_set,
            write_drain_working_set,
        )

        pending = read_drain_working_set()
        if not pending:
            return True

        if not _desired_apply_enabled():
            logger.warning(
                "node is admitting again and %d deployment(s) the drain stopped "
                "would be restored, but desired-state apply is off (set "
                "DOCIE_SERVING_DESIRED_APPLY=1): %s",
                len(pending),
                ", ".join(sorted(pending)),
            )
            return False

        with self.supervisor.lock:
            local = set(self.supervisor.records())

        restorable = {
            name
            for name in pending
            if name in local and desired.get(name, "running") == "running"
        }
        dropped = pending - restorable
        if dropped:
            logger.info(
                "not restoring %d deployment(s) the drain stopped: gone or no "
                "longer desired running: %s",
                len(dropped),
                ", ".join(sorted(dropped)),
            )
        if not restorable:
            clear_drain_working_set()
            return True

        if self._loader is None:
            logger.warning(
                "the drain stopped %d deployment(s) and no loader is wired to "
                "restore them; load them on this node: %s",
                len(restorable),
                ", ".join(sorted(restorable)),
            )
            return False

        logger.info(
            "resumed: restoring %d deployment(s) the drain stopped: %s",
            len(restorable),
            ", ".join(sorted(restorable)),
        )
        failed: set[str] = set()
        for name in sorted(restorable):
            try:
                self._loader(name)
            except Exception:  # noqa: BLE001 - one failure must not stall the rest
                logger.warning("restoring %s after a drain failed", name, exc_info=True)
                failed.add(name)
            # A cold load blocks until the model is serving, which for a
            # multi-GB GGUF outlasts the lease's staleness window -- the same
            # reason _apply_plan heartbeats between its own starts.
            self._heartbeat()

        write_drain_working_set(failed)
        if failed:
            logger.warning(
                "%d deployment(s) the drain stopped are still down; retrying "
                "next cycle",
                len(failed),
            )
        return not failed

    def _apply_plan(self, plan: object, specs: dict[str, dict[str, Any]]) -> bool:
        """Carry out a convergence plan, returning whether ALL of it succeeded.

        Each action is contained: one deployment that refuses to stop must not
        prevent the rest of the plan, and the next cycle re-plans from what
        actually happened rather than from what was intended.

        The return value is what keeps that promise. The caller records the
        applied generation only on full success, so anything that failed is
        attempted again next cycle instead of being treated as done.

        Starts go through the injected deployer, which is the control plane's
        own deploy path -- resolving a store entry, allocating a port and
        blocking on readiness is not work the repair loop should reimplement.
        With no deployer injected a start cannot be performed, which counts as
        NOT applied: logging it and recording the generation anyway would mean
        wiring the deployer later never retries the starts it had missed.

        Stops and removals are ordered after starts on purpose: converging
        towards MORE capacity before less means a generation that replaces one
        deployment with another never leaves the model unserved in between.

        Ordering alone is not enough, though, and that was the bug (#590). A
        start that FAILS used to record the failure and fall through to the
        stops regardless, so a replacement generation whose new deployment
        could not start still removed the old one -- ending with neither. The
        ordering preserved availability only on the path where nothing went
        wrong, which is the path that did not need it.

        So a failed start abandons the reducing half of the plan for this
        cycle. The generation is not recorded either way, so the next cycle
        re-plans and retries the start, and the stop happens once there is
        something to stop in favour of.

        Deliberately ALL stops, not just one paired with the failed start: the
        plan is two name lists with no link between them, so which stop was
        meant to pair with which start is not expressible here. Skipping every
        stop delays an unrelated one by a cycle; guessing the pairing wrong
        takes a model offline. One of those is recoverable.

        The singleton lease is heartbeated between actions. A start blocks in
        ``await_ready`` until the model is serving, which for a multi-GB GGUF
        is longer than the lease's staleness window -- so a plan with several
        starts would otherwise leave the heartbeat unrefreshed long enough for
        a *newly booting* serving container to judge the lease abandoned and
        claim it. This bounds that gap to one model load instead of the whole
        plan; see the note on #582 for why a single load is still a gap and
        what fixing it properly needs.
        """
        ok = True
        for name in getattr(plan, "to_load", ()):
            if self._loader is None:
                logger.warning(
                    "desired state requests a load of %s but no loader is wired",
                    name,
                )
                ok = False
                continue
            try:
                self._loader(name)
            except Exception:  # noqa: BLE001 - one failure must not stall the plan
                logger.warning("desired-state load of %s failed", name, exc_info=True)
                ok = False
            self._heartbeat()
        for name in getattr(plan, "to_start", ()):
            if self._deployer is None:
                logger.warning(
                    "desired state wants %s started but no deployer is wired; "
                    "deploy it on this node",
                    name,
                )
                ok = False
                continue
            try:
                self._deployer(name, specs.get(name, {}))
            except Exception as exc:  # noqa: BLE001 - one failure must not stall the plan
                if type(exc).__name__ == "ProvisioningError":
                    logger.info("desired-state start of %s waits: %s", name, exc)
                else:
                    logger.warning("desired-state start of %s failed", name, exc_info=True)
                ok = False
            self._heartbeat()

        if not ok:
            # Capacity is only ever reduced on a cycle where the additions
            # all succeeded. See the note above.
            logger.warning(
                "a desired-state start failed; holding this cycle's stops and "
                "removals so the capacity being replaced stays up"
            )
            return False

        for name in getattr(plan, "to_stop", ()):
            try:
                self.supervisor.stop(name)
            except Exception:  # noqa: BLE001 - one failure must not stall the plan
                logger.warning("desired-state stop of %s failed", name, exc_info=True)
                ok = False
            self._heartbeat()
        for name in getattr(plan, "to_remove", ()):
            try:
                self.supervisor.remove(name)
            except Exception:  # noqa: BLE001 - same containment
                logger.warning("desired-state removal of %s failed", name, exc_info=True)
                ok = False
            self._heartbeat()
        return ok

    def _heartbeat(self) -> None:
        """Keep this node's liveness evidence fresh mid-plan (best-effort).

        A start blocks in ``await_ready`` until the model is serving, which
        delays the NEXT cycle -- and with it both the lease heartbeat and the
        node snapshot publish. Two separate consequences, and the second is
        the expensive one:

        * the singleton lease goes unrefreshed, so a newly booting serving
          container can judge it abandoned and claim it;
        * this node's ``serving_node.updated_at`` goes stale (30s by default),
          and the router DEMOTES placements on a node that stopped reporting
          (#531). So loading a new model on a busy node drained traffic from
          that node's OTHER, healthy models onto its peers -- for the whole
          duration of the load.

        The second is why the snapshot is republished rather than just the
        lease. It is honest to do so: the staleness gate asks "has this node
        stopped reporting", and a node part-way through a load has not. The
        memory numbers are re-measured; the per-deployment RSS sum is carried
        over from the last full pass, since re-deriving it would mean
        re-recording calibration samples mid-load, which is exactly the mmap
        ramp the tracker excludes.

        Everything here is contained: this is evidence maintenance, and a
        failure to maintain it must not abort a convergence that is otherwise
        succeeding. The next cycle's own refresh is the backstop.
        """
        if self._lease is not None:
            try:
                self._lease.refresh()
            except Exception:  # noqa: BLE001 - heartbeat hiccup != failed plan
                logger.debug("lease heartbeat during convergence failed", exc_info=True)
        previous = self._last_snapshot
        if previous is None:
            return
        try:
            memory = read_node_memory()
            self._snapshot_publisher(
                NodeSnapshot(
                    total_bytes=memory.total_bytes,
                    free_bytes=memory.free_bytes,
                    source=memory.source,
                    sum_rss_bytes=previous.sum_rss_bytes,
                    reclaimable_bytes=memory.reclaimable_bytes,
                )
            )
        except Exception:  # noqa: BLE001 - same containment as the lease
            logger.debug("snapshot refresh during convergence failed", exc_info=True)

    def _observe_locked(self) -> list[ObservedDeployment]:
        records = self.supervisor.records()
        names = sorted(records)
        # Fold worker-written recency sidecars first so this cycle's view (and
        # PR-4's idle/LRU decisions) see the freshest last_served.
        stamps = recency.read_for(names, home=self._recency_home)
        self._recency_complete = True
        try:
            for name, served in self._catalog_recency(names).items():
                if served > stamps.get(name, 0.0):
                    stamps[name] = served
        except Exception:  # noqa: BLE001 - never break the cycle
            self._recency_complete = False
            logger.debug("catalog recency read failed", exc_info=True)
        if stamps:
            self.supervisor.fold_recency(stamps)
        observations: list[ObservedDeployment] = []
        for name in names:
            record = records.get(name)
            if record is None:  # removed concurrently within this cycle
                continue
            observations.append(self._observe_one(name, record))
        # Forget reconciler-local memory of deployments that no longer exist.
        self._was_ready.intersection_update(records)
        for stale in set(self._misses) - set(records):
            del self._misses[stale]
        for stale in set(self._healthy_streak) - set(records):
            del self._healthy_streak[stale]
        self._forget_removed(set(records))
        return observations

    def _observe_one(self, name: str, record: DeploymentRecord) -> ObservedDeployment:
        if record.spec.desired_state == DesiredState.STOPPED:
            return self._observe_stopped(name, record)
        return self._observe_running(name, record)

    def _observe_stopped(self, name: str, record: DeploymentRecord) -> ObservedDeployment:
        # Ensure no stray process survives a STOPPED desire (reconcile()'s
        # STOPPED branch is exactly that teardown and is idempotent).
        if record.pid is not None:
            record = self.supervisor.reconcile(name)
        self._forget(name)
        phase = "evicted" if record.activation == Activation.MANAGED else "cold"
        return self._observation(name, record, phase=phase, health_ok=False)

    def _observe_running(self, name: str, record: DeploymentRecord) -> ObservedDeployment:
        alive, reuse_error = self._process_alive(record)
        if not alive:
            return self._observe_dead(name, record, reuse_error)

        adapter = self.supervisor.adapters[record.spec.launch.runtime]
        health = adapter.health(
            record.spec.launch, timeout=record.spec.health_timeout_seconds
        )
        if health.healthy:
            record = self.supervisor.observe_health(
                name, healthy=True, tool_calls_supported=health.tool_calls_supported
            )
            if self._idle_unload_due(record):
                logger.info(
                    "deployment %s idle for > %.0fs: unloading (record + port kept, "
                    "activation=managed => auto-reloadable)",
                    name,
                    self.idle_ttl_s,
                )
                record = self.supervisor.unload(name)
                self._forget(name)
                return self._observation(name, record, phase="evicted", health_ok=False)
            self._was_ready.add(name)
            self._misses[name] = 0
            record = self._credit_healthy_cycle(name, record)
            return self._observation(
                name, record, phase="hot", health_ok=True, slot_count=health.slot_count
            )

        self._healthy_streak.pop(name, None)  # any miss restarts the streak
        detail = health.detail or f"health check returned status {health.status_code}"
        if self._was_previously_ready(name, record):
            # Previously READY and now unreachable: the FAST path. Do not wait
            # out the deploy-time health_failure_threshold=60 (~10 min).
            misses = self._misses.get(name, 0) + 1
            self._misses[name] = misses
            if misses >= self.ready_miss_threshold:
                logger.warning(
                    "deployment %s unresponsive after READY (%d misses): declaring failed",
                    name,
                    misses,
                )
                self._forget(name)
                allowed, reason = self._restart_allowed(record)
                record = self.supervisor.mark_failed(
                    name, f"unresponsive after READY: {detail}", shutdown=True
                )
                return self._maybe_restart(name, record, allowed, reason)
            record = self.supervisor.observe_health(
                name,
                healthy=False,
                detail=detail,
                tool_calls_supported=health.tool_calls_supported,
            )
            return self._observation(name, record, phase="loading", health_ok=False)

        # Never READY yet: a cold-loading GGUF. High tolerance — observe, never
        # kill; the record's own health_failure_threshold governs the deploy
        # path's degrade logic, not this loop.
        record = self.supervisor.observe_health(
            name, healthy=False, detail=detail, tool_calls_supported=health.tool_calls_supported
        )
        return self._observation(name, record, phase="loading", health_ok=False)

    def _observe_dead(
        self, name: str, record: DeploymentRecord, reuse_error: str | None
    ) -> ObservedDeployment:
        self._forget(name)
        already_declared = record.pid is None and record.state == LifecycleState.FAILED
        allowed, reason = self._restart_allowed(record)
        if not already_declared:
            logger.warning(
                "deployment %s runtime process is gone (%s)", name, reuse_error or "exited"
            )
            # shutdown=False always: the process is gone, and for a PID-reuse
            # mismatch a shutdown would SIGTERM an unrelated process.
            record = self.supervisor.mark_failed(name, reuse_error, shutdown=False)
        return self._maybe_restart(name, record, allowed, reason)

    def _maybe_restart(
        self, name: str, record: DeploymentRecord, allowed: bool, reason: str
    ) -> ObservedDeployment:
        if (
            self._repair is not None
            and _looks_like_bind_collision(record)
            and self._clock() - self._repair_last.get(name, 0.0) >= _REPAIR_RETRY_S
        ):
            # A same-port respawn cannot fix a bind collision — something else
            # holds the port. Queue a port-reallocating repair (executed after
            # the observation lock is released) instead of burning the restart
            # budget on attempts that fail identically.
            self._repair_last[name] = self._clock()
            self._repairs_due.append(name)
            queued_error = (
                f"{record.last_error or 'runtime process exited'} | "
                "port collision: redeploying on a reallocated port"
            )
            return self._observation(
                name, record, phase="loading", health_ok=False, last_error=queued_error
            )
        if allowed:
            logger.info("deployment %s: gated restart approved; respawning", name)
            record = self.supervisor.reconcile(name)
            phase = {
                LifecycleState.READY: "hot",
                LifecycleState.STARTING: "loading",
                LifecycleState.DEGRADED: "loading",
            }.get(record.state, "failed")
            return self._observation(
                name, record, phase=phase, health_ok=record.state == LifecycleState.READY
            )
        if reason:
            logger.warning("deployment %s stays failed: restart withheld (%s)", name, reason)
        last_error = record.last_error
        if reason:
            last_error = f"{last_error or 'runtime process exited'} | restart withheld: {reason}"
        return self._observation(
            name, record, phase="failed", health_ok=False, last_error=last_error
        )

    # ------------------------------------------------------- throughput probe
    def _run_due_probes(self) -> None:
        """Execute this cycle's queued probes (outside the lock). Never raises.

        Each probe is contained individually: a transport failure, a hostile
        response body or an exploding injected probe records nothing and leaves
        the cycle — and the deployment's phase — untouched. A probe that
        measured nothing usable is deliberately NOT persisted, so a transient
        bad reading cannot become this model's answer for the whole TTL. The
        per-deployment throttle spaces the retry, and the attempt budget stops
        a runtime that can never report tokens from being probed forever.
        """
        due, self._probes_due = self._probes_due, []
        for request in due:
            try:
                sample = self._probe(request)
            except Exception:  # noqa: BLE001 - a probe must never break the cycle
                logger.warning(
                    "throughput probe of %s failed", request.name, exc_info=True
                )
                self._count_failed_probe(request.name)
                continue
            if sample is None:
                self._count_failed_probe(request.name)
                continue
            if not sample.measured:
                logger.info(
                    "throughput probe of %s measured nothing usable (%s)",
                    request.name,
                    sample.detail or sample.source,
                )
                self._count_failed_probe(request.name)
                continue
            logger.info(
                "deployment %s measured at %.1f tok/s (source=%s)",
                request.name,
                sample.tokens_per_second or 0.0,
                sample.source,
            )
            self._probe_attempts.pop(request.name, None)
            self._throughput.record(request.model, sample)

    def _count_failed_probe(self, name: str) -> None:
        """Charge one unusable probe against this deployment's attempt budget."""
        attempts = self._probe_attempts.get(name, 0) + 1
        self._probe_attempts[name] = attempts
        if attempts == _PROBE_MAX_ATTEMPTS:
            logger.info(
                "deployment %s produced no usable throughput measurement in %d "
                "attempts: not probing it again until it is reloaded",
                name,
                attempts,
            )

    def _throughput_fields(
        self, name: str, record: DeploymentRecord, *, phase: str
    ) -> tuple[float | None, float | None, dt.datetime | None, str | None]:
        """This cycle's publishable throughput, queueing a probe when one is due.

        Returns ``(tokens_per_second, ttft_ms, measured_at, source)``. A
        runtime the probe is meaningless for reports ``not-applicable`` with no
        numbers; an unmeasured model reports nothing at all rather than a zero.
        """
        launch = record.spec.launch
        probeable, reason = probe_applicability(launch)
        if not probeable:
            self._hot_cycles.pop(name, None)
            return None, None, None, SOURCE_NOT_APPLICABLE

        # Consecutive-hot streak, mirroring the resource tracker's calibration
        # gate: any non-hot observation restarts it from zero.
        if phase == "hot":
            streak = self._hot_cycles.get(name, 0) + 1
            self._hot_cycles[name] = streak
        else:
            streak = 0
            self._hot_cycles.pop(name, None)

        sample = self._throughput.get(launch.model)
        now = self._clock()
        fresh = sample is not None and sample.is_fresh(now)
        if (
            phase == "hot"
            and not fresh
            and streak >= self.probe_hot_cycles
            and not self._probes_due  # at most one probe per cycle
            and now - self._probe_last.get(name, 0.0) >= _PROBE_RETRY_S
            # Give up after a few unusable probes: an unmeasurable one writes
            # no sidecar, so without this the retry timer would re-fire on this
            # runtime forever (see _PROBE_MAX_ATTEMPTS).
            and self._probe_attempts.get(name, 0) < _PROBE_MAX_ATTEMPTS
            and record.endpoint
        ):
            self._probe_last[name] = now
            self._probes_due.append(
                ProbeRequest(
                    name=name,
                    model=launch.model,
                    endpoint=record.endpoint,
                    alias=launch.alias,
                )
            )
        if sample is None or sample.tokens_per_second is None:
            return None, None, None, None
        # A stale sample is still published — with its own measured_at, so every
        # reader can see the age and say so — never re-stamped as current.
        return (
            sample.tokens_per_second,
            sample.ttft_ms,
            dt.datetime.fromtimestamp(sample.measured_at, dt.UTC),
            sample.source,
        )

    # -------------------------------------------------------------- plumbing
    def _idle_unload_due(self, record: DeploymentRecord) -> bool:
        """True when a healthy deployment crossed the idle TTL (PR-4, §4).

        Guards, in order: the feature is on (``idle_ttl_s > 0``); the
        deployment is not pinned (pinned = never evicted, idle included); the
        min-hot-time has elapsed since the last spawn (a just-loaded model is
        never immediately re-evicted); and the freshest recency signal —
        ``max(last_served, loaded_at)``, the sidecar fold having already run
        this cycle — is older than the TTL. A record with NEITHER stamp (a
        pre-PR-4 deployment that never respawned) is left alone: with no
        honest age there is no honest idle verdict.
        """
        if self.idle_ttl_s <= 0 or record.pinned or not self._recency_complete:
            return False
        now = self._clock()
        if record.loaded_at is not None and now - record.loaded_at < self.min_hot_s:
            return False
        stamps = [
            stamp for stamp in (record.last_served, record.loaded_at) if stamp is not None
        ]
        if not stamps:
            return False
        return now - max(stamps) > self.idle_ttl_s

    def _was_previously_ready(self, name: str, record: DeploymentRecord) -> bool:
        """Was this deployment ever READY? Survives a serving-service restart.

        The in-memory ``_was_ready`` set is process-local; if it were the only
        signal, restarting the serving container would re-enter the generous
        slow-load tolerance for a HUNG (alive-but-unreachable) runtime and take
        ~10 minutes to re-declare it dead. The persisted record state closes
        that hole: ``observe_health(healthy=False)`` deliberately never flips
        READY off (state transitions on misses are this loop's policy), so a
        record that reached READY still says READY in ``deployments.json``
        after a reload — derived was-readiness, no extra persistence needed.
        """
        return name in self._was_ready or record.state == LifecycleState.READY

    def _credit_healthy_cycle(self, name: str, record: DeploymentRecord) -> DeploymentRecord:
        """Count a healthy cycle; forgive the restart budget after a streak.

        ``restart_count`` otherwise only ratchets up, so ``max_restarts=5``
        would be a LIFETIME cap: five crashes spread over weeks of healthy
        uptime would leave the deployment permanently unrepairable. After
        ``healthy_reset_threshold`` consecutive healthy cycles (default 30 —
        five minutes at the 10s interval) the budget resets to zero. A crash
        storm never earns the reset: every miss or death zeroes the streak.
        """
        streak = self._healthy_streak.get(name, 0) + 1
        self._healthy_streak[name] = streak
        if streak >= self.healthy_reset_threshold and record.restart_count > 0:
            logger.info(
                "deployment %s healthy for %d consecutive cycles: "
                "resetting restart budget (was %d/%d)",
                name,
                streak,
                record.restart_count,
                record.spec.max_restarts,
            )
            record = self.supervisor.reset_restart_budget(name)
        return record

    def _process_alive(self, record: DeploymentRecord) -> tuple[bool, str | None]:
        """(alive, reuse_error): health-independent process liveness + reuse guard."""
        adapter = self.supervisor.adapters[record.spec.launch.runtime]
        if not adapter.is_running(record.pid):
            return False, None
        if record.pid is not None and record.pid_create_time is not None:
            actual = self._create_time(record.pid)  # None on NoSuchProcess => dead
            if actual is None or abs(actual - record.pid_create_time) > _CREATE_TIME_TOLERANCE_S:
                return False, (
                    f"pid {record.pid} no longer names the spawned runtime "
                    f"(create_time mismatch); treating as dead"
                )
        return True, None

    def _restart_allowed(self, record: DeploymentRecord) -> tuple[bool, str]:
        if record.spec.restart_policy == RestartPolicy.NEVER:
            return False, "restart policy is 'never'"
        if record.restart_count >= record.spec.max_restarts:
            return False, (
                f"restart budget exhausted "
                f"({record.restart_count}/{record.spec.max_restarts})"
            )
        fits, reason = self._fit_check(record)
        if not fits:
            return False, f"fit-check failed: {reason}"
        return True, ""

    def _forget(self, name: str) -> None:
        self._was_ready.discard(name)
        self._misses.pop(name, None)
        self._healthy_streak.pop(name, None)
        # A death/unload means the next hot observation belongs to a NEW
        # process with a cold page cache: the pre-probe hot streak starts over,
        # and a runtime that could not be measured before gets a fresh set of
        # attempts (the reload may be exactly what fixed it).
        self._hot_cycles.pop(name, None)
        self._probe_attempts.pop(name, None)

    def _forget_removed(self, names: set[str]) -> None:
        for stale in set(self._repair_last) - names:
            del self._repair_last[stale]
        for stale in set(self._probe_last) - names:
            del self._probe_last[stale]
        for stale in set(self._probe_attempts) - names:
            del self._probe_attempts[stale]
        for stale in set(self._hot_cycles) - names:
            del self._hot_cycles[stale]

    def _observation(
        self,
        name: str,
        record: DeploymentRecord,
        *,
        phase: str,
        health_ok: bool,
        last_error: str | None = None,
        slot_count: int | None = None,
    ) -> ObservedDeployment:
        live = phase == "hot"
        rss = 0
        if record.pid is not None and phase in {"hot", "loading"}:
            rss = self._rss_reader(record.pid)
        # Measured throughput (may queue a probe for AFTER the lock is released;
        # nothing here performs I/O beyond reading the sidecar).
        tokens_per_second, ttft_ms, throughput_at, throughput_source = (
            self._throughput_fields(name, record, phase=phase)
        )
        # Persist the computed verdict onto the record (DB-optional liveness):
        # profile_resolver reads observed_phase/observed_at as truth, keeping
        # the sticky state==READY high-water mark for was-ready detection only.
        with contextlib.suppress(KeyError):  # removed concurrently within the cycle
            record = self.supervisor.record_observation(name, phase=phase)
        return ObservedDeployment(
            name=name,
            engine=_ENGINE_BY_RUNTIME.get(record.spec.launch.runtime, "llama-server"),
            state=record.state.value,
            phase=phase,
            # "" whenever not live: readers treat "" as "no live endpoint", so
            # stale routing into a dead endpoint stops within a cycle or two.
            endpoint=(record.endpoint or "") if live else "",
            pid=record.pid,
            pid_create_time=record.pid_create_time,
            rss_bytes=rss,
            health_ok=health_ok,
            last_error=last_error if last_error is not None else record.last_error,
            model=record.spec.launch.model,
            observed_at=dt.datetime.now(dt.UTC),
            tokens_per_second=tokens_per_second,
            ttft_ms=ttft_ms,
            throughput_measured_at=throughput_at,
            throughput_source=throughput_source,
            slot_count=slot_count,
            tool_calls_supported=record.tool_calls_supported,
            context_length=record.spec.launch.context_length,
            max_tokens=record.spec.launch.max_tokens,
            timeout_seconds=record.spec.launch.timeout_seconds,
            pinned=record.pinned,
        )


__all__ = [
    "ServingReconciler",
    "ObservedDeployment",
    "ReconcilerLease",
    "ReconcilerSingletonError",
    "default_fit_check",
]
