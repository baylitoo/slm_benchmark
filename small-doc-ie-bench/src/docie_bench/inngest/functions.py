"""Inngest functions: the framework's operations as durable jobs.

Each function is triggered by an event and (best-effort) streams progress to a
realtime channel. The channel defaults to ``run:{event_id}`` but a caller may
pass its own ``channel`` in the event data so a frontend can subscribe *before*
firing the event.

Phase 1 ships ``doc/extract.requested``. Benchmark and model-deploy functions
are added in Phase 2.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import inngest

from docie_bench.evaluators.capture import AGENT_RUN_EVENT
from docie_bench.extract.routing import RoutingPolicy, RoutingResult, live_routing_audit
from docie_bench.extract.service import ExtractionService, hash_bytes
from docie_bench.inngest.client import inngest_client, serving_client
from docie_bench.inngest.realtime import (
    TOPIC_ERROR,
    TOPIC_PROGRESS,
    TOPIC_RESULT,
    TOPIC_STATUS,
    publish,
)
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.workflows.trigger_functions import workflow_triggers_poll_job
from docie_bench.platform.workflows.scheduler import workflow_schedules_tick_job
from docie_bench.serving.paths import model_store_root, serving_home
from docie_bench.serving.placement_resolver import STORE_PROFILE_PREFIX
from docie_bench.serving.profile_resolver import resolve_extraction_profile
from docie_bench.serving.resources import DEFAULT_DEPLOY_CONTEXT_LENGTH
from docie_bench.serving.seed_progress import clear_progress, write_progress
from docie_bench.settings import get_settings
from docie_bench.storage.audit import record_extraction
from docie_bench.studio.extraction_results import record_extraction_result

logger = logging.getLogger("docie_bench.inngest.functions")

MODELS_CONFIG_PATH = Path("configs/models.yaml")

# Lifecycle event names (PR-4). Fired by the api endpoints and the worker's
# cold-start-on-demand path; handled ONLY on the single-replica serving app.
LOAD_EVENT = "serving/load.requested"
UNLOAD_EVENT = "serving/unload.requested"
REPAIR_EVENT = "serving/repair.requested"
RECONFIGURE_EVENT = "serving/reconfigure.requested"
PIN_EVENT = "serving/pin.requested"

# Poll cadence for the worker-side await of a serving-side load (the worker
# reads the shared deployments.json fresh; the serving reconciler/load handler
# is what actually flips it READY).
_AUTOLOAD_POLL_INTERVAL_S = 2.0

# Per-step ceiling for the worker-side await of a serving-side load (review
# fix, design fix #7 follow-through). The size-aware budget can legitimately
# reach LOAD_TIMEOUT_CEILING_S (1800s), but the self-hosted Inngest server's
# per-step execution / Connect lease limits are NOT pinned by this repo — a
# single step blocking for the whole budget would be killed at whatever the
# server's limit is, on every attempt, and the retries would exhaust before a
# large-GGUF load that was actually succeeding finished. So the worker awaits
# in bounded chunks: each `await-deployment-ready:{i}` step blocks at most
# this long (comfortably under any plausible lease/step limit) and the durable
# step graph carries the total budget across chunks. The serving-side `load`
# step remains long-running by nature (it owns the spawn); its safety story is
# different and documented on `load_deployment_job`.
_AUTOLOAD_STEP_BUDGET_S = 60.0


def _resolve_profile(
    *, model_profile: str | None = None, deployment: str | None = None
) -> ModelProfile:
    """Resolve a model profile for an extraction job.

    Delegates to the shared resolver (see
    ``docie_bench.serving.profile_resolver``): an explicit ``deployment`` routes to
    that live runtime via the gateway mechanism, ``model_profile`` selects a
    models.yaml/deployment profile (a ``store:<name>`` ref routes via the Postgres
    placement the deploy job recorded — its PlacementError propagates too), and
    neither yields the honest default loaded from models.yaml. Unlike the old
    env-synth fallback, an unknown/not-ready explicit selector RAISES —
    ``extract_document`` surfaces it on the error topic.
    """
    return resolve_extraction_profile(model_profile=model_profile, deployment=deployment)


def _record_observability(response: Any, tenant_id: str | None) -> None:
    """Best-effort audit row + metrics for the Studio extraction path.

    Runs inside the memoized extract step, so it must never raise: a transient DB
    failure would otherwise re-run the (expensive) LLM extraction on Inngest retry
    and double-insert the audit row. NOTE: the Prometheus counters land in the
    worker's in-process registry, which is NOT scraped in Connect mode — the
    durable audit row (shared Postgres) is what actually surfaces Studio
    extractions for observability.
    """
    try:
        record_extraction(response, tenant_id=tenant_id)
    except Exception:  # noqa: BLE001 - observability must not fail/retry the job
        logger.warning("record_extraction failed for a Studio extraction", exc_info=True)


def _remote_deployment(name: str) -> dict[str, Any] | None:
    """A deployment record projected from ``model_placement`` (#562).

    Reached only when this node's file has no record, so a single-node install
    issues no catalog query at all and its freshness is untouched.

    Deliberately partial, like the Studio's listing projection: a placement row
    carries no ``desired_state``, ``activation`` or launch spec, so those keys
    stay ABSENT rather than guessed. ``_autoload_target`` therefore still
    declines to autoload a deployment owned by another node -- but now because
    the record says nothing about desired state, not because the deployment
    looked nonexistent. Request-driven autoload still does not reach another
    node; an operator's load does, through a desired-state request (#590).

    No staleness gate, matching ``profile_resolver._profile_from_placement``:
    a node that stopped reporting has not necessarily stopped serving, and
    #527 requires an already-running model to keep serving, so staleness
    demotes a replica rather than erasing it.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        row = ModelCatalog().get_placement(name)
    except CatalogUnavailableError:
        return None
    except Exception:  # noqa: BLE001 - must never fail an extraction
        logger.debug("could not read the placement for %r", name, exc_info=True)
        return None
    if row is None:
        return None
    return {
        "state": row.get("state"),
        "endpoint": row.get("endpoint"),
        "last_error": row.get("last_error"),
        "node_id": row.get("node_id"),
        # The owner publishes ``evicted`` only for a deployment its idle
        # policy unloaded (activation managed) and ``cold`` for a manual stop,
        # so the phase carries the one bit autoload needs.
        "activation": "managed" if row.get("phase") == "evicted" else None,
        # Same marker the Studio projection uses, for the same reason:
        # a caller must be able to tell a catalog projection from the
        # owning node's own record.
        "record_source": "catalog",
    }


def _request_remote_load(name: str) -> bool:
    """Ask the owning node to load ``name`` through its desired state when
    another node owns it. False when this node's own file has the record (the
    load event is then the right channel) or there is no owner to ask.

    An event reaches whichever node Inngest picks, so a load meant for another
    machine has to go through the one node-scoped channel (#590, #653).
    """
    from fastapi import HTTPException

    from docie_bench.inngest.serving_api import (
        _owning_placement,
        _remote_lifecycle,
        _route_to_owner,
    )

    # On a fleet the owner is asked directly, this node included: the event
    # would reach whichever node Inngest picks.
    try:
        if _route_to_owner(name, event=LOAD_EVENT, extra=None, remote_action="load"):
            return True
    except HTTPException as exc:
        logger.warning("load of %r not routed: %s", name, exc.detail)
        return True
    record = _read_deployment(name)
    if record is None or record.get("record_source") != "catalog":
        return False
    placement = _owning_placement(name)
    if placement is None or not placement.get("node_id"):
        return False
    try:
        _remote_lifecycle(name, placement, action="load")
    except HTTPException as exc:
        logger.warning("remote load of %r refused: %s", name, exc.detail)
    return True


def _read_deployment(name: str) -> dict[str, Any] | None:
    """The raw deployment record dict, this node's file first, or None.

    Cheap direct read (no supervisor construction, no mkdir side effects);
    best-effort — any hiccup reads as "no such deployment" so the callers
    (recency stamping, autoload detection) can never fail an extraction.

    A name this node has no file for falls back to the catalog, because the
    api/worker read ONE node's ``deployments.json``: without it a deployment
    running perfectly well on another machine reads as "no such deployment",
    and ``_poll_deployment_live`` waits out its whole budget for a replica
    that has been ready the entire time (#562).
    """
    import json

    try:
        payload = json.loads(
            (serving_home() / "deployments.json").read_text(encoding="utf-8")
        )
        record = (payload.get("deployments") or {}).get(name)
    except (OSError, ValueError):
        record = None
    if isinstance(record, dict):
        return record
    return _remote_deployment(name)


def _deployment_is_live(record: dict[str, Any]) -> bool:
    """Mirror of the resolver's ``_is_live`` gate over the raw record dict."""
    return record.get("state") == "ready" and bool(record.get("endpoint"))


def _deployment_selector_name(data: dict[str, Any]) -> str | None:
    """The deployment record name an event's ``deployment``/``model_profile``
    selector points at, with any ``store:`` prefix stripped -- else None.

    Shared by autoload target resolution and the batch fan-out capacity
    lookup: both need "which deployment record does this job's selector
    name", and a ``store:<name>`` selector routes via the placement of the
    deployment record ``<name>`` (``serve_store_model`` names the record
    after the store entry), so the prefix must be stripped identically in
    both places.
    """
    candidate = data.get("deployment") or data.get("model_profile")
    if not candidate:
        return None
    name = str(candidate)
    if name.startswith(STORE_PROFILE_PREFIX):
        name = name[len(STORE_PROFILE_PREFIX) :]
    return name


def _read_all_deployments() -> dict[str, dict[str, Any]]:
    """Every raw deployment record from the shared deployments.json, or {}.

    Best-effort mirror of :func:`_read_deployment`'s single-record read (any
    hiccup reads as "no deployments" so a capacity lookup can never fail an
    extraction) -- needed here because fan-out capacity sums OVER a
    deployment's scaled replicas (``base``, ``base-2``, ``base-3``, ...,
    see ``control_plane.replica_deployment_name``), not one record.
    """
    try:
        payload = json.loads((serving_home() / "deployments.json").read_text(encoding="utf-8"))
        deployments = payload.get("deployments")
        return deployments if isinstance(deployments, dict) else {}
    except (OSError, ValueError):
        return {}


def _replica_alias(record: dict[str, Any]) -> str:
    """The routable base a record belongs to: its launch ``--alias``.

    #530 mints record names as ``<base>-<6 hex>``, so a name pattern no longer
    identifies the replicas of one model -- it matched the positional
    ``base`` / ``base-2`` / ``base-3`` scheme that preceded it. The alias stays
    the base store name, the id the runtime answers to, which is what makes two
    records replicas of each other. Same rule as ``serving_api._replica_base``.
    """
    spec = record.get("spec") or {}
    launch = spec.get("launch") or {}
    return str(launch.get("alias") or spec.get("name") or "")


def _remote_replica_capacity(
    selector: str, positional: re.Pattern[str], known: set[str]
) -> int:
    """Slot capacity of this deployment's replicas on OTHER nodes (#562).

    #589 spreads replicas across the fleet, so this node's file holds only its
    own share: a deployment spread over three nodes priced its fan-out at one
    node's slots and processed a third of what the fleet could run at once.

    A row belongs to the group when ``selector`` is its ``name`` (a record on
    another node), its ``model_name`` (the launch alias every replica of a
    store model shares -- what ``_records_for_other_nodes`` documents it as),
    or when its name fits the pre-#530 positional scheme.

    Nodes that stopped reporting are skipped, which is where this parts company
    with routing. ``placement_resolver`` only ever uses staleness to prefer a
    better replica, never to refuse the only one, because a crashed reconciler
    still leaves llama-server serving. Pricing is the other case -- the same
    rule the node table already states for unreported capacity -- since a width
    counting a machine nobody can confirm fans a batch out onto it. Costing
    throughput is recoverable; a batch that fails mid-flight is not. The floor
    of 1 in the caller keeps the batch running either way.

    Drained nodes are skipped for a stronger reason than staleness: a drain is
    an operator DECLARING a node out of rotation, so pricing its slots fans a
    batch onto a machine being taken away. Staleness demotes; drain excludes.

    ``slot_count`` is llama-server's observed ``/slots`` value, so it is the
    concurrency the replica really offers. NULL (not live, a non-llamacpp
    engine, ``--no-slots``) contributes the same 1 the local path defaults to,
    never a guess.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.node_liveness import stale_node_ids

    catalog = ModelCatalog()
    try:
        rows = catalog.list_placements()
        snapshots = catalog.list_node_snapshots()
    except CatalogUnavailableError:
        return 0
    except Exception:  # noqa: BLE001 - a DB hiccup must not fail a batch
        logger.debug("could not price fleet replica capacity", exc_info=True)
        return 0
    stale = stale_node_ids(snapshots)
    # A drain is recorded as ``drained_at`` on the node row -- the same
    # predicate ``placement_resolver._drained_node_ids`` applies.
    drained = {
        str(row.get("node_id") or "")
        for row in snapshots
        if row.get("drained_at") and row.get("node_id")
    }
    capacity = 0
    for row in rows:
        name = str(row.get("name") or "")
        if not name or name in known:
            continue
        if selector not in (name, str(row.get("model_name") or "")) and not (
            positional.match(name)
        ):
            continue
        if row.get("state") != "ready" or not row.get("endpoint"):
            continue
        owner = str(row.get("node_id") or "")
        if owner in stale or owner in drained:
            continue
        slots = row.get("slot_count")
        capacity += slots if isinstance(slots, int) and slots > 0 else 1
    return capacity


def _batch_fanout_width(data: dict[str, Any]) -> int:
    """How many documents to extract at once for this batch's target deployment.

    Width = total concurrent-request capacity of the target deployment's LIVE
    replicas: each live replica's llama-server slot count
    (``spec.launch.n_parallel``, default 1 -- see ``RuntimeLaunchSpec`` and
    ``control_plane.serve``/``serve_store_model``), summed over every live
    record matching the ``base``/``base-2``/``base-3``/... replica naming
    convention (``control_plane.replica_deployment_name``). Batches process
    ``inputs`` in chunks of this width via ``ctx.group.parallel`` so fan-out
    tracks what the deployment can actually run at once instead of a fixed
    or unbounded guess.

    Replicas are grouped by their launch ``--alias``, not by a name pattern:
    #530 mints record names as ``<base>-<6 hex>``, so the positional
    ``base``/``base-2`` scheme the pattern matched no longer exists and every
    scaled deployment priced itself at one replica. A selector naming one
    RECORD still prices only that record.

    Replicas on other nodes count too, from their placement rows -- #589
    spreads a deployment across the fleet, so this node's file is only part of
    it (#562).

    Falls back to width 1 (today's sequential behaviour) whenever the target
    can't be resolved to any live deployment record -- an unpriceable/unknown
    deployment must never guess a wide fan-out.
    """
    name = _deployment_selector_name(data)
    if name is None:
        return 1
    records = _read_all_deployments()
    # Three ways to belong to this selector's group, and the UNION of them:
    # the record named exactly the selector, any record carrying it as a launch
    # alias (how #530 groups replicas), and the positional ``<base>-<n>`` names
    # that preceded #530. The alias rule is the one that was missing -- minted
    # names are ``<base>-<6 hex>``, which no pattern matches -- and the
    # positional rule is kept rather than replaced, because deployments created
    # before #530 still carry those names and pricing them costs nothing.
    positional = re.compile(rf"^{re.escape(name)}(?:-\d+)?$")
    group = {
        record_name: record
        for record_name, record in records.items()
        if isinstance(record, dict)
        and (
            record_name == name
            or _replica_alias(record) == name
            or positional.match(record_name)
        )
    }
    capacity = 0
    for record in group.values():
        if not _deployment_is_live(record):
            continue
        launch = (record.get("spec") or {}).get("launch") or {}
        n_parallel = launch.get("n_parallel")
        capacity += n_parallel if isinstance(n_parallel, int) and n_parallel > 0 else 1
    # ``group`` holds every local name, live or not, so a record this node owns
    # is never counted twice from its own placement row.
    capacity += _remote_replica_capacity(name, positional, set(group))
    return capacity if capacity > 0 else 1


def _autoload_target(data: dict[str, Any]) -> tuple[str, float] | None:
    """(deployment name, size-aware wait budget) when a load must precede the
    extraction — else None (PR-4 cold-start-on-demand, design §4).

    The target is the explicit ``deployment`` selector, or a ``model_profile``
    that names a deployment record. A load is warranted when the record is
    not live AND either

    * ``desired_state == running`` — a load/deploy is already in flight
      (still STARTING); the request waits instead of 502ing, or
    * ``activation == managed`` — the autoloader evicted it; a request may
      auto-reload it.

    ``activation == manual`` (user pressed Stop) NEVER auto-loads: the
    resolver then raises its honest "not a live deployment" error downstream.
    The resolver itself stays pure — this is the only side-effectful seam,
    and it lives in the worker path, not in ``resolve_extraction_profile``.

    A ``store:<name>`` selector routes via the placement of the deployment
    record ``<name>`` (``serve_store_model`` names the record after the store
    entry), so the prefix is STRIPPED before the record lookup — otherwise a
    store-routed deployment evicted by the idle TTL would never auto-reload
    and every subsequent ``store:`` extraction would hard-fail (review
    blocker).
    """
    from docie_bench.serving.lifecycle import load_timeout_s

    name = _deployment_selector_name(data)
    if name is None:
        return None
    record = _read_deployment(name)
    if record is None or _deployment_is_live(record):
        return None
    spec = record.get("spec") or {}
    desired = str(spec.get("desired_state") or "")
    activation = str(record.get("activation") or "")
    if desired != "running" and activation != "managed":
        return None  # manual cold (or unknown): stays cold until explicit Start
    launch = spec.get("launch") or {}
    model_path = launch.get("model")
    timeout = load_timeout_s(str(model_path) if model_path else None)
    return name, timeout


async def _poll_deployment_live(
    name: str,
    *,
    timeout_s: float,
    interval_s: float = _AUTOLOAD_POLL_INTERVAL_S,
) -> dict[str, Any]:
    """One BOUNDED await chunk: poll until live or ``timeout_s`` elapses.

    Returns ``{"ready": bool, ...}`` instead of raising, so the durable step
    loop in ``_ensure_deployment_live`` can chain chunks without burning a
    step retry on an honest not-yet-ready. The worker cannot observe the
    serving container's processes; it polls the shared ``deployments.json``
    that the serving service ``_save()``s as the load progresses.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        record = _read_deployment(name)
        if record is not None and _deployment_is_live(record):
            return {
                "ready": True,
                "deployment": name,
                "state": "ready",
                "endpoint": record.get("endpoint"),
            }
        remaining = deadline - loop.time()
        if remaining <= 0:
            return {
                "ready": False,
                "deployment": name,
                "last_error": (record or {}).get("last_error"),
            }
        await asyncio.sleep(min(interval_s, remaining))


async def _await_deployment_live(
    name: str,
    *,
    timeout_s: float,
    interval_s: float = _AUTOLOAD_POLL_INTERVAL_S,
) -> dict[str, Any]:
    """Wait (bounded, size-aware) until ``name`` is READY with an endpoint.

    Fails honestly ONLY after the generous size-aware budget (design fix #7)
    — never a fast 502 on a cold managed deployment. Direct-await flavour of
    :func:`_poll_deployment_live` for callers outside a durable step graph.
    """
    outcome = await _poll_deployment_live(name, timeout_s=timeout_s, interval_s=interval_s)
    if outcome.get("ready"):
        return outcome
    detail = outcome.get("last_error")
    raise TimeoutError(
        f"deployment {name!r} did not become ready within {timeout_s:.0f}s"
        + (f" (last_error: {detail})" if detail else "")
    )


async def _ensure_deployment_live(
    step: Any,
    data: dict[str, Any],
    channel: str,
    *,
    step_budget_s: float = _AUTOLOAD_STEP_BUDGET_S,
    poll_interval_s: float = _AUTOLOAD_POLL_INTERVAL_S,
    step_prefix: str = "",
) -> str | None:
    """Durable cold-start-on-demand orchestration for ``extract_document``.

    Returns the target deployment name once live (or ``None`` when no
    autoload was needed). Two review fixes are load-bearing here:

    * **The plan is itself a durable step** (``plan-autoload``): evaluated
      outside a step, a function-level retry would re-read
      ``deployments.json``, possibly see the deployment live NOW, and replay
      a DIFFERENT step sequence than the memoized attempt — a
      non-deterministic step graph. Memoizing the decision keeps the graph
      identical across retries.
    * **The wait is chunked** (``await-deployment-ready:{i}``): each chunk
      blocks at most ``step_budget_s`` (see ``_AUTOLOAD_STEP_BUDGET_S``), so
      no single step depends on the Inngest server's unpinned step/lease
      ceiling while the durable graph still carries the full size-aware
      budget. Raises ``TimeoutError`` only after the whole budget.
    """
    # step_prefix keeps step ids unique when one function warms several
    # deployments (agent-run-evaluate, one per judge model).
    plan = await step.run(f"{step_prefix}plan-autoload", lambda: _autoload_target(data))
    if plan is None:
        return None
    # step.run memoization JSON-round-trips the tuple into a list.
    target, budget_s = str(plan[0]), float(plan[1])
    await publish(channel, TOPIC_STATUS, {"state": "loading", "deployment": target})
    remote = await step.run(
        f"{step_prefix}request-remote-load", lambda: _request_remote_load(target)
    )
    if not remote:
        await step.send_event(
            f"{step_prefix}request-load",
            inngest.Event(name=LOAD_EVENT, data={"name": target}),
        )
    remaining = budget_s
    index = 0
    last: dict[str, Any] | None = None
    while remaining > 0:
        chunk = min(step_budget_s, remaining)
        last = await step.run(
            f"{step_prefix}await-deployment-ready:{index}",
            lambda chunk=chunk: _poll_deployment_live(
                target, timeout_s=chunk, interval_s=poll_interval_s
            ),
        )
        if last is not None and last.get("ready"):
            return target
        remaining -= chunk
        index += 1
    detail = (last or {}).get("last_error")
    raise TimeoutError(
        f"deployment {target!r} did not become ready within {budget_s:.0f}s"
        + (f" (last_error: {detail})" if detail else "")
    )


def _stamp_deployment_recency(*, explicit: str | None, profile_name: str) -> None:
    """Stamp the per-deployment recency sidecar after a served extraction (PR-1).

    ``last_served`` is the PR-4 LRU/idle input; it must be written by the code
    path that actually serves traffic — this scaled worker — but workers must
    NEVER write ``deployments.json`` (single-writer, design §0.1/P1). So the
    stamp goes to ``serving-state/recency/<name>`` (atomic single-key sidecar,
    monotonic max semantics) and the serving-side reconciler folds it into the
    record. Delegates to the shared :func:`recency.stamp_served_profile` (the
    same seam the direct API endpoints and the benchmark runner use), which
    stamps the explicit ``deployment`` selector when given, else the resolved
    profile name iff it names a deployment record — including ``store:<name>``
    profiles, whose prefix is stripped to the record name (review blocker: an
    unstamped store-routed deployment read as idle forever and was evicted
    mid-use).
    """
    from docie_bench.serving import recency

    recency.stamp_served_profile(profile_name, deployment=explicit)


def _resolve_executor(data: dict[str, Any]) -> tuple[Any, str | None]:
    """The thing that runs this event's extraction: a single-model service, or
    a router over a saved routing policy's stages -- ``(executor, policy_name)``.

    The worker-side twin of api.py's ``resolve_extraction_executor``: same
    contract (``routing_policy`` names a policy saved via
    /v1/studio/routing-policies; mutually exclusive with a model selector; every
    stage resolved UP FRONT so a cold escalation target fails at event time,
    not on the document that finally needed it), resolved through THIS side's
    ``_resolve_profile`` so a stage may be a live deployment or a ``store:``
    ref exactly like a single-model event's selector.
    """
    routing_policy = data.get("routing_policy")
    if not routing_policy:
        return (
            ExtractionService(
                _resolve_profile(
                    model_profile=data.get("model_profile"), deployment=data.get("deployment")
                )
            ),
            None,
        )
    if data.get("model_profile") or data.get("deployment"):
        raise ValueError(
            "'routing_policy' is mutually exclusive with 'model_profile'/'deployment': "
            "a policy names its model profiles per stage"
        )
    from docie_bench.benchmark.routing_config import build_extraction_router
    from docie_bench.studio.routing_policies import get_routing_policy

    record = get_routing_policy(routing_policy)
    if record is None:
        raise ValueError(
            f"routing policy {routing_policy!r} not found -- save one via "
            "POST /v1/studio/routing-policies (or pick it in the Studio)"
        )
    policy = RoutingPolicy.model_validate(record["policy"])
    profiles = {stage.name: _resolve_profile(model_profile=stage.name) for stage in policy.stages}
    return build_extraction_router(policy, profiles), routing_policy


async def _run_extraction(data: dict[str, Any]) -> dict[str, Any]:
    """Run one extraction from event data; returns a JSON-serializable result."""
    schema_name = data.get("schema_name", "invoice")
    schema_mode = "static"
    dynamic_schema: dict[str, Any] | None = None
    inline_dynamic_schema = data.get("dynamic_schema")
    dynamic_schema_name = data.get("dynamic_schema_name")
    if inline_dynamic_schema:
        # #462: a schema the caller hasn't (or won't) save yet -- the Studio's
        # "test this schema" action posts the candidate spec straight through
        # here instead of round-tripping it via POST /schemas/dynamic first.
        # Nothing is written to the dynamic_schemas registry; this spec lives
        # for exactly this one job.
        schema_mode = "dynamic"
        dynamic_schema = inline_dynamic_schema
        schema_name = str(inline_dynamic_schema.get("document_type") or schema_name)
    elif dynamic_schema_name:
        # ExtractionService already accepts schema_mode="dynamic" + an inline
        # spec (extract/service.py) -- resolve the saved spec by name here so
        # the caller doesn't have to supply the full field list every request.
        from docie_bench.studio.dynamic_schemas import get_dynamic_schema

        saved = get_dynamic_schema(dynamic_schema_name)
        if saved is None:
            raise ValueError(f"dynamic schema {dynamic_schema_name!r} not found")
        schema_mode = "dynamic"
        dynamic_schema = saved["spec"]
        schema_name = dynamic_schema_name
    language = data.get("language")
    executor, routing_policy = _resolve_executor(data)

    def _finish(outcome: Any) -> dict[str, Any]:
        # A router returns a RoutingResult; unwrap it into the same
        # ExtractionResponse the single-model path returns, with the audit
        # (per-stage output stripped) on ``routing`` -- identical shape to
        # the sync /v1/extract/* routes, via the shared helper.
        if isinstance(outcome, RoutingResult):
            # A RoutingResult only comes from a router, only built with a policy.
            assert routing_policy is not None, "a RoutingResult implies a routing_policy"
            if outcome.response is None:
                raise ValueError(
                    f"routing policy {routing_policy!r} produced no extraction: "
                    f"{outcome.audit.terminal_reason} "
                    f"(decision={outcome.audit.terminal_decision.value}, "
                    f"attempts={outcome.audit.attempts})"
                )
            response = outcome.response.model_copy(
                update={"routing": live_routing_audit(outcome, policy_name=routing_policy)}
            )
        else:
            response = outcome
        _record_observability(response, tenant_id)
        # Recency: stamp the profile that actually ANSWERED (a router's winning
        # stage), so an escalation target used only for hard documents still
        # reads as active instead of becoming the first idle-eviction victim.
        _stamp_deployment_recency(
            explicit=data.get("deployment"), profile_name=response.model_profile
        )
        return response.model_dump(mode="json")

    tenant_id = data.get("tenant_id")
    text = data.get("text")
    if text is not None:
        outcome = await executor.extract_from_text(
            text=text,
            ocr_blocks=None,
            schema_name=schema_name,
            schema_mode=schema_mode,
            dynamic_schema=dynamic_schema,
            language=language,
            document_hash=hash_bytes(text.encode("utf-8")),
            metadata={"source": "inngest"},
        )
        return _finish(outcome)

    content_b64 = data.get("content_b64")
    if not content_b64:
        raise ValueError("extract event must include either 'text' or 'content_b64'")
    try:
        raw = base64.b64decode(content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"content_b64 is not valid base64: {exc}") from exc

    filename = data.get("filename") or "document"
    suffix = Path(filename).suffix or ".pdf"
    settings = get_settings()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        outcome = await executor.extract_from_file(
            path=tmp_path,
            ocr_backend_name=data.get("ocr_backend") or settings.default_ocr_backend,
            schema_name=schema_name,
            schema_mode=schema_mode,
            dynamic_schema=dynamic_schema,
            language=language,
            metadata={"source": "inngest", "filename": filename},
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    return _finish(outcome)


@inngest_client.create_function(
    fn_id="doc-extract",
    trigger=inngest.TriggerEvent(event="doc/extract.requested"),
)
async def extract_document(ctx: inngest.Context) -> dict[str, Any]:
    """Extract structured data from one document.

    Event ``data``:
      - ``text`` (str)            -- raw document text, OR
      - ``content_b64`` (str)     -- base64-encoded document bytes (PDF/image)
      - ``filename`` (str)        -- used to infer file type for ``content_b64``
      - ``schema_name`` (str)     -- target schema (default ``"invoice"``)
      - ``deployment`` (str?)     -- name of a LIVE deployment to route to (wins
                                     over ``model_profile``; not-ready => error)
      - ``model_profile`` (str?)  -- profile from configs/models.yaml (or a live
                                     deployment name)
      - ``ocr_backend`` (str?)    -- OCR backend for ``content_b64``
      - ``language`` (str?)
      - ``channel`` (str?)        -- realtime channel to publish to

    Cold-start-on-demand (PR-4, design §4 + review fixes): when the request
    targets a cold/evicted MANAGED deployment (or one whose load is already
    in flight — including via a ``store:<name>`` selector), this worker fires
    ``serving/load.requested`` at the single-replica serving service and
    WAITS. The whole orchestration is durable steps (see
    ``_ensure_deployment_live``): the autoload DECISION is memoized as its
    own step so a function-level retry replays the identical step graph, and
    the wait is chunked so no single step outruns the Inngest server's
    step/lease limits. A step retry re-fires an IDEMPOTENT load (the
    serving-side per-deployment lock makes N concurrent requests one spawn)
    instead of double-spawning. The request never 502s on a cold managed
    deployment; it fails honestly only after the generous size-aware budget.
    TTFT for that first request = model load time — explicitly accepted. A
    MANUALLY stopped deployment is never auto-loaded.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")
    tenant_id = str(data.get("tenant_id") or "anonymous")

    await publish(channel, TOPIC_STATUS, {"state": "started", "schema": data.get("schema_name")})
    try:
        await _ensure_deployment_live(ctx.step, data, channel)
        result = await ctx.step.run("extract", lambda: _run_extraction(data))
    except Exception as exc:  # noqa: BLE001 - surface error to the channel then re-raise
        await publish(channel, TOPIC_ERROR, {"message": str(exc)})
        # Durable counterpart to the realtime error topic above -- see
        # ExtractionRunResult's docstring for why GET /v1/studio/runs/{id}
        # needs this rather than relying on Inngest's own proxy.
        record_extraction_result(
            event_id=ctx.event.id, tenant_id=tenant_id, status="failed", error=str(exc)
        )
        raise
    await publish(channel, TOPIC_RESULT, result)
    record_extraction_result(
        event_id=ctx.event.id, tenant_id=tenant_id, status="completed", output=result
    )
    return result


# Artifacts persisted to the durable store, in (filename, media_type) order. The
# large predictions.jsonl only ever lands in the blob store, never Postgres.
_BENCHMARK_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("metrics.json", "application/json"),
    ("report.html", "text/html; charset=utf-8"),
    ("predictions.jsonl", "application/x-ndjson"),
)


def benchmark_idempotency_key(data: dict[str, Any]) -> str:
    """Stable dedup key for a benchmark request.

    A caller may pass an explicit ``idempotency_key`` (e.g. to force a fresh run
    with a nonce); otherwise it is derived from the run-defining fields so a
    double-fire of the *same* request resolves to the existing run. Bookkeeping
    like ``channel`` and ``tenant_id`` is excluded so it does not perturb the key.
    """
    import hashlib
    import json

    provided = data.get("idempotency_key")
    if provided:
        return str(provided)
    fields = (
        "dataset",
        "split",
        "model_profile",
        "routing_policy",
        "routing_policy_name",
        "schema_name",
        "concurrency",
        "repeat",
        "language",
    )
    material = {key: data.get(key) for key in fields}
    digest = hashlib.sha256(
        json.dumps(material, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return f"bench-{digest[:32]}"


async def _run_benchmark_job(data: dict[str, Any], *, event_id: str) -> dict[str, Any]:
    """Run a benchmark and persist its artifacts to the durable store.

    Returns a path-independent record ``{event_id, status, metrics, artifacts}``
    where each artifact carries an addressable ``uri`` (``/v1/studio/artifacts/{id}``)
    reachable from the api/web replicas — never a worker-local filesystem path.
    """
    import json

    from docie_bench.benchmark.runner import run_benchmark
    from docie_bench.studio.store import default_run_store

    dataset = data.get("dataset")
    if not dataset:
        raise ValueError("benchmark event must include a 'dataset' reference or path")

    store = default_run_store()
    idempotency_key = benchmark_idempotency_key(data)
    tenant_id = str(data.get("tenant_id") or "anonymous")
    routing_policy = data.get("routing_policy")
    routing_policy_name = data.get("routing_policy_name")
    # Resolved (existence-checked, not yet materialized to disk) before the
    # idempotency claim below -- an unresolvable name fails the same way it
    # always has, before any run row is created. The temp file itself is
    # deferred until AFTER the dedup check (see saved_policy's second use
    # further down): materializing it here, before knowing whether this call
    # is a redelivery/duplicate that's about to short-circuit, leaked a temp
    # file on every deduplicated invocation (a routine case, not an edge
    # case -- Inngest redelivers, and the shipped UI's own double-submit
    # protection doesn't stop a duplicate idempotency key from ever reaching
    # here).
    saved_policy: dict[str, Any] | None = None
    if routing_policy_name:
        from docie_bench.studio.routing_policies import get_routing_policy

        saved_policy = get_routing_policy(routing_policy_name)
        if saved_policy is None:
            raise ValueError(f"routing policy {routing_policy_name!r} not found")
    # StudioRun.model_profile is String(128) (studio/models.py) and Postgres raises
    # DataError on an over-length insert rather than truncating (unlike sqlite, which
    # is why an unbounded label wouldn't have failed the test suite). routing_policy
    # is an unbounded raw request path -- NOT runner.py's own "routed:<policy-
    # version>" label (that's the *parsed policy's* short version field, unavailable
    # here since the YAML hasn't been loaded yet at claim time). Use just the
    # filename (or the registry name, for a saved policy -- more informative than
    # a random temp filename), hard-capped, so a long/nested config path can never
    # overflow the column and crash this insert (which sits outside the try/except
    # below, so a DataError here would propagate unhandled and retry-loop
    # identically forever).
    routing_label = (
        f"routed:{routing_policy_name}"[:128]
        if routing_policy_name
        else f"routed:{Path(routing_policy).name}"[:128]
        if routing_policy
        else None
    )

    # Idempotency: claim the run row BEFORE doing work. A redelivery (same
    # event id) or a duplicate trigger (same idempotency key) short-circuits to
    # the existing record instead of running the benchmark a second time.
    if store.enabled:
        outcome, record = store.claim(
            event_id=event_id,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            dataset=str(dataset),
            # A routed run has no single model_profile -- label it so the run
            # index/Results list shows something informative rather than a blank.
            model_profile=routing_label or data.get("model_profile"),
            schema_name=data.get("schema_name", "invoice"),
        )
        if outcome == "exists":
            logger.info("benchmark run %s deduplicated (key=%s)", event_id, idempotency_key)
            return record
    else:
        logger.warning("no DATABASE_URL: benchmark artifacts are not durably indexed")

    # A saved policy has no filesystem path -- run_benchmark only accepts
    # routing_policy_path, so it's materialized to a private temp file (JSON
    # is valid YAML, so load_routing_policy's yaml.safe_load reads it
    # unchanged) here, past the dedup short-circuit above, and cleaned up in
    # the `finally` below regardless of outcome. If both routing_policy and
    # routing_policy_name somehow reach here (unreachable through the API --
    # studio_api.py's trigger_benchmark already 422s a request carrying more
    # than one of routing_policy/routing_policy_name/model_profile -- but not
    # defended against a hand-crafted event), the saved policy wins, same
    # "trust the worker-level check, not just the request-level one" stance
    # as model_profile vs. routing_policy below.
    routing_policy_temp_file: str | None = None
    if saved_policy is not None:
        fd, routing_policy_temp_file = tempfile.mkstemp(prefix="routing-policy-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(saved_policy["policy"], fh)
        routing_policy = routing_policy_temp_file

    try:
        try:
            result = await run_benchmark(
                dataset_path=dataset,
                models_config_path=MODELS_CONFIG_PATH,
                # Mutually exclusive (studio_api.py's trigger_benchmark already 422s a
                # request carrying both) -- routing_policy_path wins here defensively
                # rather than trusting that guard alone, since run_benchmark itself
                # raises ValueError on both being set, which would fail the run instead
                # of the request.
                model_profile=data.get("model_profile") if not routing_policy else None,
                routing_policy_path=Path(routing_policy) if routing_policy else None,
                concurrency=int(data.get("concurrency", 1)),
                repeat=int(data.get("repeat", 1)),
                schema_name=data.get("schema_name", "invoice"),
                language=data.get("language"),
                split=data.get("split"),
            )
        except Exception as exc:  # noqa: BLE001 - record failure so the run can retry
            if store.enabled:
                store.fail(event_id=event_id, error=str(exc))
            raise
    finally:
        if routing_policy_temp_file:
            with contextlib.suppress(OSError):
                os.unlink(routing_policy_temp_file)

    metrics: dict[str, Any] = {}
    try:
        metrics = json.loads(Path(result.metrics_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("could not read metrics at %s", result.metrics_path)

    if not store.enabled:
        # Degraded mode: no durable index. Return metrics inline (still deliverable)
        # but no addressable artifacts.
        return {"event_id": event_id, "status": "completed", "metrics": metrics, "artifacts": []}

    paths = {
        "metrics.json": result.metrics_path,
        "report.html": result.report_path,
        "predictions.jsonl": result.predictions_path,
    }
    stored: list[tuple[str, Any]] = []
    for name, media_type in _BENCHMARK_ARTIFACTS:
        source = Path(paths[name])
        if not source.exists():
            continue
        blob = store.blobs.put(name=name, content=source.read_bytes(), media_type=media_type)
        stored.append((name, blob))
    return store.complete(event_id=event_id, metrics=metrics, artifacts=stored)


# ---------------------------------------------------------------------------
# Batch extraction: N documents, one durable job, per-document steps.
# ---------------------------------------------------------------------------

_BATCH_RESULT_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("results.jsonl", "application/x-ndjson"),
    ("results.csv", "text/csv"),
)

_BATCH_PER_DOC_KEYS = (
    "schema_name",
    "dynamic_schema_name",
    "deployment",
    "model_profile",
    # #231's worker-side _resolve_executor reads this key: every document of
    # the batch runs through the saved policy's escalation ladder.
    "routing_policy",
    "ocr_backend",
    "language",
    "tenant_id",
)


async def _batch_extract_one(
    data: dict[str, Any], item: dict[str, Any], position: int
) -> dict[str, Any]:
    """Extract ONE batch document; never raises. Returns the per-item outcome
    dict that is both memoized by the step AND persisted via record_batch_item
    -- a bad PDF records ``failed`` with its error and the batch continues.
    Reuses ``_run_extraction`` per document so model resolution, dynamic
    schemas, observability and recency are inherited, not duplicated.

    Async because step bodies run ON the worker's event loop here (see
    ``extract_document``: ``step.run("extract", lambda: _run_extraction(data))``
    hands Inngest a coroutine) -- an ``asyncio.run`` inside a step would
    raise "cannot be called from a running event loop"."""
    from docie_bench.studio.batch_store import record_batch_item
    from docie_bench.studio.store import default_blob_store

    event_id = str(data["event_id"])
    started = time.perf_counter()
    try:
        content = default_blob_store().read(str(item["relkey"]))
        per_doc = {k: v for k, v in data.items() if k in _BATCH_PER_DOC_KEYS}
        per_doc["content_b64"] = base64.b64encode(content).decode("ascii")
        per_doc["filename"] = item["filename"]
        response = await _run_extraction(per_doc)
        latency = int((time.perf_counter() - started) * 1000)
        record_batch_item(
            event_id=event_id,
            position=position,
            status="done",
            result=response,
            latency_ms=latency,
        )
        return {
            "position": position,
            "filename": item["filename"],
            "status": "done",
            "result": response,
            "latency_ms": latency,
        }
    except Exception as exc:  # noqa: BLE001 - one bad document must not kill the batch
        latency = int((time.perf_counter() - started) * 1000)
        error = f"{type(exc).__name__}: {exc}"
        record_batch_item(
            event_id=event_id,
            position=position,
            status="failed",
            error=error,
            latency_ms=latency,
        )
        return {
            "position": position,
            "filename": item["filename"],
            "status": "failed",
            "error": error,
            "latency_ms": latency,
        }


def _flatten_batch_row(outcome: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """One CSV row for one document. Top-level extraction fields flatten to
    ``field.value`` / ``field.amount``+``field.currency`` (the wrapper
    shape); nested/list fields become JSON text. Practical for a spreadsheet;
    lossless only in the JSONL. Appends any new column names to ``columns``."""
    base_cols = ("position", "filename", "status", "error", "latency_ms")
    row: dict[str, Any] = {c: outcome.get(c) for c in base_cols}
    result = outcome.get("result") or {}
    row["model_profile"] = result.get("model_profile")
    row["node_id"] = (result.get("served_by") or {}).get("node")
    for field, node in (result.get("result") or {}).items():
        keys: tuple[str, ...]
        if isinstance(node, dict) and "amount" in node:
            row[f"{field}.amount"] = node.get("amount")
            row[f"{field}.currency"] = node.get("currency")
            keys = (f"{field}.amount", f"{field}.currency")
        elif isinstance(node, dict) and "value" in node:
            row[f"{field}.value"] = node.get("value")
            keys = (f"{field}.value",)
        else:
            row[field] = json.dumps(node, ensure_ascii=False) if node is not None else None
            keys = (field,)
        for k in keys:
            if k not in columns:
                columns.append(k)
    return row


def _batch_write_results(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Materialize every item's outcome as JSONL + CSV into the shared blob
    store; returns the artifact refs the batch row records."""
    import csv
    import io

    from docie_bench.studio.store import default_blob_store

    jsonl = "".join(json.dumps(o, ensure_ascii=False, sort_keys=True) + "\n" for o in outcomes)
    columns: list[str] = [
        "position",
        "filename",
        "status",
        "error",
        "latency_ms",
        "model_profile",
        "node_id",
    ]
    flat_rows = [_flatten_batch_row(o, columns) for o in outcomes]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(flat_rows)

    blobs = default_blob_store()
    stored: list[dict[str, Any]] = []
    payloads = (jsonl.encode("utf-8"), buf.getvalue().encode("utf-8"))
    for (name, media_type), content in zip(_BATCH_RESULT_ARTIFACTS, payloads, strict=True):
        blob = blobs.put(name=name, content=content, media_type=media_type)
        stored.append(
            {
                "name": name,
                "relkey": blob.relkey,
                "media_type": media_type,
                "size_bytes": blob.size_bytes,
                "sha256": blob.sha256,
            }
        )
    return stored


async def _deliver_batch_webhook(data: dict[str, Any], record: dict[str, Any]) -> None:
    """POST the settled batch summary to the caller's ``callback_url``.

    Best-effort with 3 attempts (2s/8s backoff): a dead receiver must NEVER
    fail (or retry) the batch itself -- results are already durable, the
    webhook is a courtesy signal. With ``callback_secret`` set the exact body
    bytes are HMAC-SHA256-signed into ``X-DocIE-Signature`` (hex) so the
    receiver can authenticate the sender. The payload carries RELATIVE result
    URIs -- the api's public base URL is deployment-specific knowledge the
    worker does not have; the receiver prefixes its own.
    """
    callback_url = data.get("callback_url")
    if not callback_url:
        return
    import hashlib
    import hmac as hmac_mod

    event_id = str(record.get("event_id") or data.get("event_id") or "")
    payload = {
        "event": "batch.settled",
        "event_id": event_id,
        "name": record.get("name"),
        "status": record.get("status"),
        "schema_name": record.get("schema_name"),
        "total_items": record.get("total_items"),
        "done_items": record.get("done_items"),
        "failed_items": record.get("failed_items"),
        "error": record.get("error"),
        "results": {
            "jsonl": f"/v1/studio/batches/{event_id}/results.jsonl",
            "csv": f"/v1/studio/batches/{event_id}/results.csv",
            "detail": f"/v1/studio/batches/{event_id}",
        },
    }
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    secret = data.get("callback_secret")
    if secret:
        headers["X-DocIE-Signature"] = hmac_mod.new(
            str(secret).encode("utf-8"), body, hashlib.sha256
        ).hexdigest()
    delays = (0.0, 2.0, 8.0)
    for attempt, delay in enumerate(delays, start=1):
        if delay:
            await asyncio.sleep(delay)
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    str(callback_url), content=body, headers=headers, timeout=10.0
                )
            if response.status_code < 400:
                return
            last_error = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        logger.warning(
            "batch webhook attempt %d/%d to %s failed: %s",
            attempt,
            len(delays),
            callback_url,
            last_error,
        )


@inngest_client.create_function(
    fn_id="batch-extract",
    trigger=inngest.TriggerEvent(event="doc/batch.requested"),
)
async def batch_extract_job(ctx: inngest.Context) -> dict[str, Any]:
    """Extract N documents as one durable job with per-document steps.

    Event ``data``: ``inputs`` (``[{filename, relkey, size_bytes}]`` -- blob
    keys, never bytes; the trigger route stashed the documents in the shared
    ArtifactBlobStore), plus the same schema/model selectors as a single
    extraction, applied to every document, and ``channel``/``tenant_id``/
    ``name``.

    Durability: the run row + one PENDING item per document are claimed
    BEFORE any work (redelivery of a completed batch is a no-op; a retry of
    a running one keeps the item progress it already made). Each document is
    its own memoized step -- a crash on document 150 resumes at 150. A
    document's failure is caught INSIDE its step (``_batch_extract_one``
    never raises): it records ``failed`` and the batch continues, so the
    run's terminal status is ``completed`` with ``failed_items > 0``, not a
    dead job. Only a whole-run error (claim failed, deployment never came
    up) marks the run ``failed``.

    Fan-out: ``inputs`` runs in chunks of ``_batch_fanout_width`` documents,
    each chunk dispatched together via ``ctx.group.parallel`` so Inngest's
    server can run them concurrently instead of one at a time -- width
    matches the target deployment's live capacity (falls back to 1, i.e.
    fully sequential, when that can't be determined). Still one memoized
    step per document either way.
    """
    from docie_bench.studio.batch_store import (
        BatchStoreUnavailableError,
        claim_batch_run,
        settle_batch_run,
    )

    data = dict(ctx.event.data or {})
    event_id = str(ctx.event.id)
    data["event_id"] = event_id
    channel = str(data.get("channel") or f"batch:{event_id}")
    raw_inputs = data.get("inputs")
    inputs: list[dict[str, Any]] = [
        dict(i) for i in (raw_inputs if isinstance(raw_inputs, list) else []) if isinstance(i, dict)
    ]
    routing_policy = data.get("routing_policy")
    selector = (
        f"policy:{routing_policy}"
        if routing_policy
        else data.get("deployment") or data.get("model_profile")
    )
    selectors = {
        key: data[key]
        for key in (
            "deployment",
            "model_profile",
            "routing_policy",
            "ocr_backend",
            "language",
            "dynamic_schema_name",
        )
        if data.get(key)
    }

    await publish(channel, TOPIC_STATUS, {"state": "started", "total": len(inputs)})
    try:
        async def _claim() -> tuple[str, dict[str, Any]]:
            return claim_batch_run(
                event_id=event_id,
                channel=channel,
                tenant_id=str(data.get("tenant_id") or "anonymous"),
                name=str(data.get("name") or f"batch of {len(inputs)}"),
                schema_name=str(data.get("schema_name") or "invoice"),
                model_selector=str(selector) if selector else None,
                filenames=[str(i["filename"]) for i in inputs],
                input_relkeys=[str(i["relkey"]) if i.get("relkey") else None for i in inputs],
                selectors=selectors or None,
                callback_url=str(data["callback_url"]) if data.get("callback_url") else None,
            )

        outcome, record = await ctx.step.run("claim", _claim)
        if outcome == "exists":
            await publish(channel, TOPIC_RESULT, record)
            return record
        # Bring the (single) target deployment up ONCE for the whole batch,
        # not per document -- same cold-start orchestration as one extraction.
        await _ensure_deployment_live(ctx.step, data, channel)

        outcomes: list[dict[str, Any]] = []

        async def _width() -> int:
            return _batch_fanout_width(data)

        # Its own memoized step -- like plan-autoload above, evaluated outside
        # a step this would re-read deployments.json on every replay (this
        # function replays at least once per chunk) and could reshuffle chunk
        # boundaries mid-batch if capacity changes between replays, which
        # would make the step graph non-deterministic across retries.
        width: int = await ctx.step.run("fanout-width", _width)
        positioned = list(enumerate(inputs))
        for start in range(0, len(positioned), width):
            chunk = positioned[start : start + width]

            def _step_call(item: dict[str, Any], position: int) -> Any:
                async def _one() -> dict[str, Any]:
                    return await _batch_extract_one(data, item, position)

                return lambda: ctx.step.run(f"doc-{position}", _one)

            # ctx.group.parallel collects a ResponseInterrupt per not-yet-
            # memoized step, so the server can schedule this chunk's steps
            # concurrently instead of one at a time; a real (non-interrupt)
            # exception from one callable would abort the whole group before
            # the others are even discovered. That never happens here: _one
            # only ever calls _batch_extract_one, which never raises (a bad
            # document is caught INSIDE it and returned as a "failed"
            # outcome) -- so partial-failure isolation survives unchanged.
            chunk_outcomes = await ctx.group.parallel(
                tuple(_step_call(item, position) for position, item in chunk)
            )
            # Width matches the target's live capacity (or falls back to 1),
            # so this chunk's steps run concurrently via Inngest's own
            # server-side scheduling -- see ``_batch_fanout_width``. Progress
            # is published per outcome as this chunk resolves; nothing here
            # assumes document order, so it stays correct even if a future
            # SDK version (or ``parallel_mode=RACE``) returns chunk results
            # in a different order than submitted.
            for outcome in chunk_outcomes:
                outcomes.append(outcome)
                done = sum(1 for o in outcomes if o["status"] == "done")
                await publish(
                    channel,
                    TOPIC_PROGRESS,
                    {
                        "total": len(inputs),
                        "done": done,
                        "failed": len(outcomes) - done,
                        "current": outcome["filename"],
                        "percent": round(100 * len(outcomes) / max(len(inputs), 1), 1),
                    },
                )

        async def _write() -> list[dict[str, Any]]:
            return _batch_write_results(outcomes)

        artifacts = await ctx.step.run("write-results", _write)

        async def _settle() -> dict[str, Any] | None:
            return settle_batch_run(event_id=event_id, status="completed", artifacts=artifacts)

        result = await ctx.step.run("settle", _settle)

        async def _notify() -> None:
            fallback = {"event_id": event_id, "status": "completed"}
            await _deliver_batch_webhook(data, result or fallback)

        # Its own memoized step AFTER settle: results are durable before any
        # receiver hears about them, and a fn-level retry never re-notifies.
        await ctx.step.run("notify", _notify)
    except BatchStoreUnavailableError as exc:
        await publish(channel, TOPIC_ERROR, {"message": str(exc)})
        raise
    except Exception as exc:  # noqa: BLE001 - whole-run failure: record it, surface it, re-raise
        failed_record = settle_batch_run(event_id=event_id, status="failed", error=str(exc))
        await publish(channel, TOPIC_ERROR, {"message": str(exc)})
        # A failure is exactly what a webhook consumer wants to hear about.
        # Direct call (no step): the fn is about to re-raise, and the helper
        # itself never raises.
        await _deliver_batch_webhook(
            data, failed_record or {"event_id": event_id, "status": "failed", "error": str(exc)}
        )
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result or {}


@inngest_client.create_function(
    fn_id="benchmark-run",
    trigger=inngest.TriggerEvent(event="benchmark/run.requested"),
    # Platform-level dedup over 24h; complements the durable DB claim below so a
    # double-fire cannot double-run even before the worker records anything.
    idempotency="event.data.idempotency_key",
)
async def run_benchmark_job(ctx: inngest.Context) -> dict[str, Any]:
    """Run a full benchmark over a dataset and persist addressable artifacts.

    Event ``data``: ``dataset`` (required), ``split``, ``model_profile``,
    ``schema_name``, ``concurrency``, ``repeat``, ``language``, ``channel``,
    ``tenant_id`` (bound at trigger time), ``idempotency_key`` (optional).
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")
    event_id = ctx.event.id

    await publish(channel, TOPIC_STATUS, {"state": "started", "dataset": data.get("dataset")})
    try:
        result = await ctx.step.run(
            "benchmark", lambda: _run_benchmark_job(data, event_id=event_id)
        )
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        await publish(channel, TOPIC_ERROR, {"message": str(exc)})
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


@lru_cache(maxsize=1)
def _serving_control_plane() -> Any:
    from docie_bench.serving.control_plane import ControlPlane

    return ControlPlane.from_defaults()


# RuntimeKind value -> gateway/extraction "engine" (the serving backend flavour
# the placement resolver keys its style defaults on).
_ENGINE_BY_RUNTIME: dict[str, str] = {
    "llamacpp": "llama-server",
    "ollama": "ollama",
    "encoder": "encoder",
    "multi_vector": "multi_vector",
    "dense_embedding": "dense_embedding",
}


def _record_deploy_placement(*, model_name: str, record: Any) -> None:
    """Persist a runtime-specified deployment's placement.

    Only the ``serve`` (explicit runtime) path records here: store-model deploys
    (``up``) record their placement inside the control plane's
    ``serve_store_model`` seam, which host-native ``docie up`` shares — so CLI
    and job deploys stay symmetric (mirroring ``_clear_placement`` on stop).
    Best-effort: without DATABASE_URL the catalog is unavailable — log and skip
    (the deploy itself still succeeds, it is just not discoverable).
    NOTE: the recorded endpoint is the control plane's worker-local
    ``127.0.0.1`` URL; making it an advertised/reachable address is the
    endpoint-binding follow-up.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    if not isinstance(record, dict):
        return
    spec = record.get("spec") or {}
    launch = spec.get("launch") or {}
    runtime = str(launch.get("runtime") or "")
    try:
        ModelCatalog().record_placement(
            str(spec.get("name") or model_name),
            model_name=model_name,
            engine=_ENGINE_BY_RUNTIME.get(runtime, runtime or "llama-server"),
            endpoint=str(record.get("endpoint") or ""),
            state=str(record.get("state") or "unknown"),
        )
    except CatalogUnavailableError:
        logger.warning(
            "no DATABASE_URL: placement for %r not recorded; store:%s will not resolve",
            model_name,
            model_name,
        )


async def _run_deploy(data: dict[str, Any]) -> Any:
    """Deploy a model via the control plane (in-worker subprocess runtime).

    Bare ``model`` (a store-entry name) => ``up`` (GGUF/CPU store model);
    an explicit ``runtime`` => ``serve``. Returns the JSON-safe deployment record.
    """
    model = data.get("model")
    if not model:
        raise ValueError("deploy event must include 'model'")
    cp = _serving_control_plane()
    runtime = data.get("runtime")
    raw_n_parallel = data.get("n_parallel")
    n_parallel = int(raw_n_parallel) if raw_n_parallel is not None else 1
    raw_cache_reuse = data.get("cache_reuse")
    cache_reuse = int(raw_cache_reuse) if raw_cache_reuse is not None else None
    raw_chat_template_file = data.get("chat_template_file")
    chat_template_file = str(raw_chat_template_file) if raw_chat_template_file else None
    raw_batch_size = data.get("batch_size")
    batch_size = int(raw_batch_size) if raw_batch_size is not None else None
    raw_ubatch_size = data.get("ubatch_size")
    ubatch_size = int(raw_ubatch_size) if raw_ubatch_size is not None else None
    raw_numa = data.get("numa")
    numa = str(raw_numa) if raw_numa else None
    raw_cpu_threads = data.get("cpu_threads")
    cpu_threads = int(raw_cpu_threads) if raw_cpu_threads is not None else None
    raw_cpu_threads_batch = data.get("cpu_threads_batch")
    cpu_threads_batch = int(raw_cpu_threads_batch) if raw_cpu_threads_batch is not None else None
    raw_cache_type_k = data.get("cache_type_k")
    cache_type_k = str(raw_cache_type_k) if raw_cache_type_k else None
    raw_cache_type_v = data.get("cache_type_v")
    cache_type_v = str(raw_cache_type_v) if raw_cache_type_v else None
    raw_reasoning_budget = data.get("reasoning_budget")
    reasoning_budget = int(raw_reasoning_budget) if raw_reasoning_budget is not None else None
    raw_reasoning_budget_message = data.get("reasoning_budget_message")
    reasoning_budget_message = (
        str(raw_reasoning_budget_message) if raw_reasoning_budget_message else None
    )
    raw_flash_attn = data.get("flash_attn")
    flash_attn = str(raw_flash_attn) if raw_flash_attn else None
    raw_timeout = data.get("timeout_seconds")
    timeout_seconds = float(raw_timeout) if raw_timeout is not None else None
    if runtime:
        record = await cp.serve(
            model,
            name=data.get("name"),
            runtime=runtime,
            replicas=int(data.get("replicas", 1)),
            max_tokens=(
                int(data["max_tokens"]) if data.get("max_tokens") is not None else None
            ),
            n_parallel=n_parallel,
            cache_reuse=cache_reuse,
            chat_template_file=chat_template_file,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            numa=numa,
            cpu_threads=cpu_threads,
            cpu_threads_batch=cpu_threads_batch,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            reasoning_budget=reasoning_budget,
            reasoning_budget_message=reasoning_budget_message,
            flash_attn=flash_attn,
            timeout_seconds=timeout_seconds,
        )
        # Runtime-specified deploys bypass serve_store_model, so record here;
        # the `up` path records inside the control-plane seam it shares with
        # host-native `docie up` (see _record_deploy_placement's docstring).
        _record_deploy_placement(model_name=str(model), record=record)
    else:
        # No port => the control plane auto-allocates the first free port in
        # DOCIE_SERVING_PORT_RANGE_* (record + socket pre-filtered). An explicit
        # port is honored verbatim. Drop the old 8088 fallback: pinning it here
        # made auto-allocation dead code and collided every concurrent deploy.
        raw_port = data.get("port")
        raw_dep_name = data.get("deployment_name")
        record = await cp.up(
            model,
            port=int(raw_port) if raw_port is not None else None,
            context_length=int(data.get("context_length", DEFAULT_DEPLOY_CONTEXT_LENGTH)),
            max_tokens=(
                int(data["max_tokens"]) if data.get("max_tokens") is not None else None
            ),
            # Scale: a distinct record name for another replica of `model`
            # (control_plane.serve_store_model looks the weights up by `model`).
            deployment_name=str(raw_dep_name) if raw_dep_name else None,
            n_parallel=n_parallel,
            cache_reuse=cache_reuse,
            chat_template_file=chat_template_file,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            numa=numa,
            cpu_threads=cpu_threads,
            cpu_threads_batch=cpu_threads_batch,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            reasoning_budget=reasoning_budget,
            reasoning_budget_message=reasoning_budget_message,
            flash_attn=flash_attn,
            timeout_seconds=timeout_seconds,
        )
    return record


@serving_client.create_function(
    fn_id="serving-deploy",
    trigger=inngest.TriggerEvent(event="serving/deploy.requested"),
    # No platform concurrency limit: a global one let a long load on one node
    # block deploys on every node. Overcommit is prevented per node by
    # control_plane._DEPLOY_LOCK around _DefaultSupervisor.serve/serve_store_model.
)
async def deploy_model_job(ctx: inngest.Context) -> Any:
    """Deploy a model so it can serve the gateway/benchmark.

    Event ``data``: ``model`` (required, store-entry name or model id),
    ``runtime``, ``name``, ``port``, ``context_length``, ``replicas``, ``channel``.

    Reachability (PR-1): the runtime now binds ``DOCIE_SERVING_BIND_HOST``
    (0.0.0.0) and the DeploymentRecord advertises ``DOCIE_SERVING_ADVERTISE_HOST``
    — the single-replica ``serving`` compose service's own name (pinned in
    docker-compose.yml, independent of any legacy .env value) — so the api
    container resolves a cross-container-reachable endpoint that always names
    the one node that ran the deploy.

    Belt-and-suspenders: the control plane still FAILS FAST at deploy time when
    the advertise host resolves to more than one address (see
    ``_DefaultSupervisor._guard_deterministic_advertise``), surfacing a clear
    error on the ``error`` topic instead of recording a flaky endpoint. Also
    needs the ``llama-server`` binary on PATH + a seeded model store; without
    them deploys fail cleanly on the ``error`` topic.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "started", "model": data.get("model")})
    try:
        result = await ctx.step.run("deploy", lambda: _run_deploy(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        await publish(channel, TOPIC_ERROR, {"message": str(exc)})
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_delete(data: dict[str, Any]) -> Any:
    """Tear a deployment down for real: process, record, port, placement row."""
    name = data.get("name")
    if not name:
        raise ValueError("delete event must include 'name'")
    cp = _serving_control_plane()
    return await cp.remove(str(name))


@serving_client.create_function(
    fn_id="serving-delete",
    trigger=inngest.TriggerEvent(event="serving/delete.requested"),
)
async def delete_deployment_job(ctx: inngest.Context) -> Any:
    """Real teardown (PR-1): the only path that DELETEs a placement row.

    Event ``data``: ``name`` (required, the deployment record name), ``channel``.

    Runs on the single-replica ``serving`` service (it holds the Popen handle
    to kill). Kills the runtime process, deletes the deployment record (which
    frees its port reservation — ``_reserved_ports`` scans records), and
    DELETEs the ``model_placement`` row. An unknown name surfaces a KeyError
    on the error topic.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "deleting", "name": data.get("name")})
    try:
        result = await ctx.step.run("delete", lambda: _run_delete(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("delete_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(str(channel), str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


def _required_name(data: dict[str, Any], action: str) -> str:
    name = data.get("name")
    if not name:
        raise ValueError(f"{action} event must include 'name'")
    return str(name)


async def _run_load(data: dict[str, Any]) -> Any:
    """Bring a deployment hot via the shared control plane (serving-side).

    Idempotent by construction: the ControlPlane routes through the
    per-deployment LoadCoordinator lock, so a re-delivered/retried event (or N
    concurrent requests from scaled workers) can never double-spawn — the
    design fix #7 precondition for running the load as its own durable step.
    May evict LRU unpinned victims when that (and only that) makes the load
    fit (design §4 eviction policy).
    """
    cp = _serving_control_plane()
    return await cp.load(_required_name(data, "load"))


@serving_client.create_function(
    fn_id="serving-load",
    trigger=inngest.TriggerEvent(event=LOAD_EVENT),
)
async def load_deployment_job(ctx: inngest.Context) -> Any:
    """Cold-start a deployment on the single-replica serving service (PR-4).

    Event ``data``: ``name`` (required), ``channel``. Runs ONLY on ``serving``
    (the sole holder of the Popen handles). Blocks through a size-aware
    ``await_ready`` inside a worker thread; publishes the final record.

    Step-budget contract (review fix): this ``load`` step is long-running by
    nature — it owns the spawn and can legitimately block up to
    ``LOAD_TIMEOUT_CEILING_S`` (1800s), and the self-hosted Inngest server's
    per-step execution / lease ceiling is NOT pinned by this repo. Safety
    does not depend on it: if the server kills an attempt at its limit, the
    underlying ``asyncio.to_thread`` worker thread keeps loading in-process
    (threads are not cancelled), and the RETRY blocks on the coordinator's
    per-deployment load lock until that original spawn finishes, then
    returns the hot record as an idempotent no-op. Attempts therefore
    CONVERGE — the tolerated wall-clock load time is roughly (retries + 1) x
    the server's per-attempt limit, and no attempt can ever double-spawn.
    The worker-side wait never relies on this at all: it awaits in bounded
    ``_AUTOLOAD_STEP_BUDGET_S`` chunks (see ``_ensure_deployment_live``).
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "loading", "name": data.get("name")})
    try:
        result = await ctx.step.run("load", lambda: _run_load(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("load_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(channel, str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_unload(data: dict[str, Any]) -> Any:
    """The DISTINCT unload path (design fix #3): evict, never clear."""
    cp = _serving_control_plane()
    return await cp.unload(_required_name(data, "unload"))


@serving_client.create_function(
    fn_id="serving-unload",
    trigger=inngest.TriggerEvent(event=UNLOAD_EVENT),
)
async def unload_deployment_job(ctx: inngest.Context) -> Any:
    """Evict a deployment: kill the process, KEEP the record + port + row.

    Event ``data``: ``name`` (required), ``channel``. Distinct from a user
    Stop: the record flips ``activation=managed`` (phase=evicted), so the
    next request to it auto-reloads instead of failing — where Stop stays
    ``manual``/cold until an explicit Start.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "unloading", "name": data.get("name")})
    try:
        result = await ctx.step.run("unload", lambda: _run_unload(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("unload_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(channel, str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_repair(data: dict[str, Any]) -> Any:
    """Recover a stuck deployment on a (re)allocated port (no delete+recreate)."""
    cp = _serving_control_plane()
    raw_port = data.get("port")
    port = int(raw_port) if raw_port is not None else None
    return await cp.repair(_required_name(data, "repair"), port=port)


@serving_client.create_function(
    fn_id="serving-repair",
    trigger=inngest.TriggerEvent(event=REPAIR_EVENT),
)
async def repair_deployment_job(ctx: inngest.Context) -> Any:
    """Recover a stuck/failed deployment (bind-loop / exhausted budget).

    Event ``data``: ``name`` (required), optional ``port`` (None = auto-
    reallocate), ``channel``. Runs ONLY on ``serving`` (holds the Popen
    handles): rebuilds the same launch on a new port, killing the old pid and
    resetting the restart budget. Blocks through ``await_ready`` in a worker
    thread; publishes the final record.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "repairing", "name": data.get("name")})
    try:
        result = await ctx.step.run("repair", lambda: _run_repair(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("repair_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(channel, str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_reconfigure(data: dict[str, Any]) -> Any:
    """Replace editable defaults on an existing deployment."""
    cp = _serving_control_plane()
    raw_context = data.get("context_length")
    if raw_context is None:
        raise ValueError("reconfigure event must include 'context_length'")
    raw_max_tokens = data.get("max_tokens")
    return await cp.reconfigure(
        _required_name(data, "reconfigure"),
        context_length=int(raw_context),
        max_tokens=int(raw_max_tokens) if raw_max_tokens is not None else None,
    )


@serving_client.create_function(
    fn_id="serving-reconfigure",
    trigger=inngest.TriggerEvent(event=RECONFIGURE_EVENT),
)
async def reconfigure_deployment_job(ctx: inngest.Context) -> Any:
    """Persist deployment defaults and restart the runtime when it is hot."""
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(channel, TOPIC_STATUS, {"state": "reconfiguring", "name": data.get("name")})
    try:
        result = await ctx.step.run("reconfigure", lambda: _run_reconfigure(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("reconfigure_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(channel, str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_pin(data: dict[str, Any]) -> Any:
    cp = _serving_control_plane()
    return await cp.pin(_required_name(data, "pin"), pinned=bool(data.get("pinned", True)))


@serving_client.create_function(
    fn_id="serving-pin",
    trigger=inngest.TriggerEvent(event=PIN_EVENT),
)
async def pin_deployment_job(ctx: inngest.Context) -> Any:
    """Set/clear a deployment's eviction shield (PR-4).

    Event ``data``: ``name`` (required), ``pinned`` (bool, default true),
    ``channel``. Handled on ``serving`` because ``pinned`` lives in
    ``deployments.json`` and only the serving service may write that file
    (single-writer, P1) — the api must never flip it in place.
    """
    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    await publish(
        channel,
        TOPIC_STATUS,
        {"state": "pinning", "name": data.get("name"), "pinned": data.get("pinned", True)},
    )
    try:
        result = await ctx.step.run("pin", lambda: _run_pin(data))
    except Exception as exc:  # noqa: BLE001 - surface error then re-raise
        logger.exception("pin_deployment_job failed (name=%s)", data.get("name"))
        await _publish_error_safely(channel, str(exc))
        raise
    await publish(channel, TOPIC_RESULT, result)
    return result


async def _run_seed_ollama(data: dict[str, Any]) -> dict[str, Any]:
    """Seed a GGUF from the host's Ollama into the store + record it in the catalog."""
    from docie_bench.serving.model_store import ModelStore

    reference = data.get("reference")
    name = data.get("name")
    family = data.get("family", "openai_chat")
    # Explicit vision projector for needs_mmproj families (e.g. nuextract3) whose
    # pulled GGUF ships no projector layer — the store otherwise refuses the seed.
    mmproj = data.get("mmproj") or None
    if not reference or not name:
        raise ValueError("seed event must include 'reference' and 'name'")

    store = ModelStore(model_store_root())
    # Blocking file I/O (hard-link or copy of multi-GB blobs, plus a one-time
    # full-file rehash to verify integrity) -> off the loop. The rehash adds one
    # multi-GB read per seed; acceptable as a one-time, threaded cost.
    # Same per-name lock as the HF seeds and the publication: replacing the
    # files while they are being hashed and uploaded would publish wrong bytes.
    async with _seed_lock(str(name)):
        entry = await asyncio.to_thread(
            store.seed_from_ollama, reference, name=name, family=family, mmproj_source=mmproj
        )
    # Shared with the HF seeds: no-catalog degrades to store-only success,
    # a FAILED catalog write compensates (removes the on-disk entry) and
    # re-raises so the seed stays all-or-nothing. This path previously carried
    # an inline copy of that logic, which had already drifted twice from the
    # helper (directory sizing, threaded vs blocking compensation).
    return await asyncio.to_thread(_register_seed_in_catalog, store, entry, name)


async def _publish_error_safely(channel: str, message: str) -> None:
    """Publish an error-topic message without ever masking the caller's error.

    ``publish`` is already best-effort, but if a misconfigured realtime backend
    makes it raise, that exception must not replace the original job failure on
    the way out of an ``except``. Swallow-and-log here so the caller can re-raise
    the ORIGINAL exception.
    """
    try:
        await publish(channel, TOPIC_ERROR, {"message": message})
    except Exception:  # noqa: BLE001 - a failed error-publish must not mask the original
        logger.exception("failed to publish error to channel %s", channel)


@serving_client.create_function(
    fn_id="serving-seed-ollama",
    trigger=inngest.TriggerEvent(event="serving/seed.requested"),
)
async def seed_ollama_job(ctx: inngest.Context) -> dict[str, Any]:
    """Seed a model from the host Ollama into the GGUF store.

    Event ``data``: ``reference`` (e.g. "qwen2.5:1.5b"), ``name`` (store name),
    ``family`` (default "openai_chat"), ``channel``, ``tenant_id``.
    """
    from docie_bench.studio.seed_store import claim_seed_run, complete_seed_run, fail_seed_run

    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    # Durable record BEFORE any download work -- see SeedRun's docstring for
    # why this exists (the Downloads tab's only source of truth once the job
    # settles; the realtime topic and progress sidecar are both ephemeral).
    # "exists" means a REDELIVERY of an already-completed seed: don't
    # re-download, answer with what's already durable.
    outcome, claimed = claim_seed_run(
        event_id=ctx.event.id,
        channel=channel,
        tenant_id=str(data.get("tenant_id") or "anonymous"),
        kind="ollama",
        name=str(data.get("name") or ""),
        reference=str(data["reference"]) if data.get("reference") is not None else None,
    )
    if outcome == "exists":
        # The download is durable, but a replay can land before its
        # publication finished: let that step run (memoized when it did).
        done = claimed.get("result") or {}
        await ctx.step.run("publish-to-repository", lambda: _auto_publish(data, done, channel))
        return done

    await publish(channel, TOPIC_STATUS, {"state": "seeding", "reference": data.get("reference")})
    try:
        result = await ctx.step.run("seed-ollama", lambda: _run_seed_ollama(data))
    except Exception as exc:  # noqa: BLE001 - log traceback, surface error, re-raise
        # logger.exception BEFORE publish so a full traceback lands in worker logs
        # even when realtime is unconfigured (empty logs were how seed failures
        # went invisible). _publish_error_safely guards against a publish that
        # itself raises masking the original. Same pattern belongs on the
        # extract/deploy jobs (follow-up); scoped here to the seed job.
        logger.exception(
            "seed_ollama_job failed (reference=%s name=%s)",
            data.get("reference"),
            data.get("name"),
        )
        fail_seed_run(event_id=ctx.event.id, error=str(exc))
        await _publish_error_safely(channel, str(exc))
        raise
    complete_seed_run(event_id=ctx.event.id, result=result)
    await ctx.step.run("publish-to-repository", lambda: _auto_publish(data, result, channel))
    # The seed already SUCCEEDED (blob transferred, index + catalog written) and
    # is durable. A post-success realtime publish sits OUTSIDE the try/except, so
    # if this publish raised it would mark the whole run failed even though the
    # work is done — and Inngest would then RETRY a completed seed. Guard it: a
    # result-publish failure is logged, never fatal (the UI still recovers the
    # result via /runs polling).
    try:
        await publish(channel, TOPIC_RESULT, result)
    except Exception:  # noqa: BLE001 - result is durable; a failed publish must not fail the run
        logger.exception("failed to publish seed result to channel %s", channel)
    return result


async def run_node_seed(args: dict[str, Any]) -> None:
    """A seed addressed to THIS node through its request queue (#595).

    Events on the shared serving app reach whichever node Inngest picks, so a
    seed meant for one node arrives as a node request instead. Same download
    code and lock as the event jobs; the outcome goes to the request row and
    the Downloads record keyed by the request id.
    """
    from docie_bench.studio.seed_store import complete_seed_run, fail_seed_run

    data = dict(args)
    request_id = str(data.pop("request_id"))
    channel = str(data.get("channel") or f"seed:{request_id}")
    error: str | None = None
    interrupted = False
    await publish(channel, TOPIC_STATUS, {"state": "seeding", "node_id": data.get("node_id")})
    try:
        if data.get("kind") == "ollama":
            result = await _run_seed_ollama(data)
        elif data.get("kind") == "repository":
            async with _seed_lock(str(data["name"])):
                result = await asyncio.to_thread(_materialize_here, data)
        else:
            result = await _run_seed_hf(data, channel)
    except asyncio.CancelledError:
        # Worker shutdown: the request stays "running" so the next start resumes it.
        interrupted = True
        raise
    except Exception as exc:  # noqa: BLE001 - recorded on the request and the run
        logger.exception("node seed %s failed (name=%s)", request_id, data.get("name"))
        error = str(exc) or type(exc).__name__
        await asyncio.to_thread(fail_seed_run, event_id=request_id, error=error)
        await _publish_error_safely(channel, error)
    else:
        await asyncio.to_thread(complete_seed_run, event_id=request_id, result=result)
        if data.get("kind") != "repository":
            await _auto_publish(data, result, channel)
        try:
            await publish(channel, TOPIC_RESULT, result)
        except Exception:  # noqa: BLE001 - the result is durable
            logger.exception("failed to publish seed result to channel %s", channel)
    finally:
        if not interrupted:
            await _settle_node_seed(request_id, channel, error)


async def _auto_publish(
    data: dict[str, Any], result: dict[str, Any], channel: str
) -> dict[str, Any] | None:
    """After a Hugging Face / Ollama download, publish it to the shared
    repository when this node is set to (central). Never fails the seed."""
    from docie_bench.serving.model_repository import auto_publish
    from docie_bench.serving.model_store import ModelStore

    name = str(result.get("name") or data.get("name") or "")
    if not name:
        return None
    store = ModelStore(model_store_root())
    async with _seed_lock(name):
        outcome = await asyncio.to_thread(auto_publish, store, name)
    if outcome is not None:
        state = "publish_failed" if "error" in outcome else "published"
        try:
            await publish(channel, TOPIC_STATUS, {"state": state, **outcome})
        except Exception:  # noqa: BLE001 - informational only
            logger.debug("could not announce the publication of %s", name, exc_info=True)
    return outcome


def _materialize_here(data: dict[str, Any]) -> dict[str, Any]:
    """Pull a published model into this node's store (blocking; run in a thread)."""
    from docie_bench.serving.materialize import materialize
    from docie_bench.serving.model_repository import repository_from_settings
    from docie_bench.serving.model_store import ModelStore

    repository = repository_from_settings()
    if repository is None:
        raise RuntimeError(
            "this node has no shared model repository configured "
            "(DOCIE_MODEL_STORE_S3_BUCKET); seed it from Hugging Face instead"
        )
    name = str(data["name"])
    store = ModelStore(model_store_root())
    result = materialize(repository, store, name, str(data["digest"]))
    # Same as the source seeds: the central Studio lists models from the catalog.
    _register_seed_in_catalog(store, store.entry(name), name)
    return result


async def _settle_node_seed(request_id: str, channel: str, error: str | None) -> None:
    from docie_bench.serving.catalog import ModelCatalog

    await asyncio.to_thread(clear_progress, channel)
    try:
        await asyncio.to_thread(ModelCatalog().finish_node_request, request_id, error=error)
    except Exception:  # noqa: BLE001 - the seed itself is settled
        logger.exception("could not record the outcome of node seed %s", request_id)


# One asyncio lock per store name, serializing seed attempts for that name on
# the single-replica serving service: a big download can exceed the Inngest step
# lease and get RETRIED while the first attempt is still running. The retry then
# blocks here, and once it proceeds it RESUMES the partial (or no-ops if the
# first already registered) — so overlapping attempts can never append to the
# same .part and corrupt it, and no work is redone.
_SEED_LOCKS: dict[str, asyncio.Lock] = {}


def _seed_lock(name: str) -> asyncio.Lock:
    lock = _SEED_LOCKS.get(name)
    if lock is None:
        lock = _SEED_LOCKS[name] = asyncio.Lock()
    return lock


def _entry_size_bytes(entry: Any) -> int | None:
    """On-disk size of a store entry — a file's size, or a snapshot dir's tree sum."""
    path = entry.model_path
    if not path.exists():
        return None
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size


def _register_seed_in_catalog(store: Any, entry: Any, name: str) -> dict[str, Any]:
    """Catalog-register a freshly seeded entry (shared by ollama + HF seeds).

    Same two failure modes as documented on the Ollama path: no catalog
    configured -> store-only success with a warning; a configured catalog whose
    write FAILS -> compensate (remove the on-disk entry) and re-raise so the
    seed stays all-or-nothing.
    """
    from docie_bench.serving.catalog import (
        CatalogUnavailableError,
        ModelCatalog,
        available_backends,
    )
    from docie_bench.serving.model_store import FAMILIES

    size = _entry_size_bytes(entry)
    try:
        return ModelCatalog().upsert(entry, size_bytes=size)
    except CatalogUnavailableError:
        contract = FAMILIES.get(entry.family)
        logger.warning(
            "no catalog configured (no DATABASE_URL): seed %r written to the store but "
            "NOT catalog-registered (store-only; Studio will not list it until a catalog "
            "is configured)",
            name,
        )
        return {
            "name": entry.name,
            "family": entry.family,
            "vision": bool(contract and contract.vision),
            "available_backends": available_backends(entry.family),
            "has_mmproj": entry.mmproj_path is not None,
            "source": entry.source,
            "size_bytes": size,
            "placement": None,
            "created_at": None,
            "updated_at": None,
            "catalog_registered": False,
        }
    except Exception:  # noqa: BLE001 - configured catalog write FAILED: compensate then re-raise
        try:
            store.remove_entry(name)
        except Exception:  # noqa: BLE001 - log; never shadow the original error
            logger.exception("seed compensation remove_entry failed for %r", name)
        # A RE-seed can hit this with a catalog row from the earlier successful
        # seed still present — after remove_entry that row points at deleted
        # files, and the Studio would list a model nothing can deploy. Drop it
        # too (best-effort; the DB just failed, so this may fail as well).
        try:
            ModelCatalog().delete(name)
        except Exception:  # noqa: BLE001 - log; never shadow the original error
            logger.warning("seed compensation catalog delete failed for %r", name, exc_info=True)
        raise


async def _run_seed_hf(
    data: dict[str, Any],
    channel: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Download a GGUF straight from the Hugging Face Hub into the store.

    Streams download progress to the run channel's ``progress`` topic
    (throttled), then registers the entry exactly like the Ollama seed
    (store + catalog, all-or-nothing). ``needs_mmproj`` families auto-download
    the repo's vision projector when it ships one, and refuse loudly when it
    doesn't.
    """
    from docie_bench.serving.hf_hub import (
        default_store_name,
        download_file,
        download_snapshot,
        list_repo_ggufs,
        list_snapshot_files,
        pick_gguf,
        pick_mmproj,
    )
    from docie_bench.serving.model_store import (
        ModelStore,
        ModelStoreError,
        get_family,
        validate_store_name,
    )

    repo = data.get("repo")
    if not repo:
        raise ValueError("seed-hf event must include 'repo'")
    repo = str(repo)
    quant = str(data.get("quant") or "") or None
    # A collection/batch applies one quant across heterogeneous repos → the
    # quant is a PREFERENCE (fall back to best-available per repo), not a hard
    # requirement that fails a repo lacking that exact quant.
    quant_prefer = bool(data.get("quant_prefer", False))
    family = str(data.get("family") or "openai_chat")
    name = str(data.get("name") or "") or default_store_name(repo)
    contract = get_family(family)  # fail fast on an unknown family

    # Validated BEFORE it becomes a path. `name` comes straight from the
    # request body (SeedHfRequest.name, unconstrained until now), and the very
    # next line joins it under the store root -- so a name carrying parent
    # segments put the download itself outside the store, beside the node id
    # and deployments.json, before anything else in this job ran.
    validate_store_name(name)

    store = ModelStore(model_store_root())
    tmp_dir = store.root / ".hf-downloads" / name

    throttle = {"at": 0.0, "percent": -100.0}

    def _progress_reporter(stage: str, filename: str):
        async def report(received: int, total: int | None) -> None:
            percent = (received / total * 100.0) if total else None
            now = time.monotonic()
            done = percent is not None and percent >= 100.0
            if not done:
                if percent is None and now - throttle["at"] < 3.0:
                    return
                if (
                    percent is not None
                    and percent - throttle["percent"] < 3.0
                    and now - throttle["at"] < 2.0
                ):
                    return
            throttle["at"] = now
            throttle["percent"] = percent if percent is not None else throttle["percent"]
            payload = {
                "stage": stage,
                "file": filename,
                "received_bytes": received,
                "total_bytes": total,
                "percent": round(percent, 1) if percent is not None else None,
            }
            await publish(channel, TOPIC_PROGRESS, payload)
            # Also persist it so the polling fallback (realtime down) shows the
            # same percentage — the realtime publish above is best-effort only.
            await asyncio.to_thread(write_progress, channel, payload)

        return report

    # Snapshot families are a multi-file safetensors SNAPSHOT, not a GGUF —
    # download the whole tree and register it as a directory entry so the
    # runtime loads it locally (no network at deploy time). Every
    # ``FamilyContract.snapshot`` family shares the exact same progress/
    # registration machinery: analyzer (encoder) checkpoints, the LAST-RESORT
    # transformers/AutoModel path, and multi-vector (ColBERT) retrievers.
    if contract.snapshot:
        async with _seed_lock(name):
            with contextlib.suppress(ModelStoreError):
                done = store.entry(name)
                if done.model_path.exists():
                    return await asyncio.to_thread(
                        _register_seed_in_catalog, store, done, name
                    )
            try:
                async with httpx.AsyncClient(transport=transport) as client:
                    snap_files = await list_snapshot_files(repo, client=client)
                    await publish(
                        channel,
                        TOPIC_STATUS,
                        {
                            "state": "downloading",
                            "repo": repo,
                            "files": len(snap_files),
                            "size_bytes": sum(f.size_bytes or 0 for f in snap_files) or None,
                        },
                    )
                    snapshot_tmp = tmp_dir / "snapshot"
                    await download_snapshot(
                        repo,
                        snap_files,
                        snapshot_tmp,
                        client=client,
                        progress=_progress_reporter("download-snapshot", repo),
                    )
                await publish(channel, TOPIC_STATUS, {"state": "registering", "name": name})
                entry = await asyncio.to_thread(
                    store.add_snapshot,
                    name=name,
                    family=family,
                    snapshot_dir=snapshot_tmp,
                    source=f"hf:{repo}",
                    link=True,
                )
                result = await asyncio.to_thread(_register_seed_in_catalog, store, entry, name)
            except BaseException:
                # KEEP the staging dir, exactly like the GGUF branch below: the
                # downloader resumes per-file (.part + Range), so a retry of a
                # 20-file snapshot killed on file 19 re-fetches only the
                # remainder. The old unconditional cleanup here destroyed the
                # 19 completed files too. Success cleans up right after.
                raise
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return result

    async with _seed_lock(name):
        # Idempotent: a prior attempt already downloaded + registered this name →
        # re-run only the cheap catalog upsert and skip the (multi-GB) download.
        with contextlib.suppress(ModelStoreError):
            done = store.entry(name)
            if done.model_path.exists():
                return await asyncio.to_thread(_register_seed_in_catalog, store, done, name)
        try:
            async with httpx.AsyncClient(transport=transport) as client:
                files = await list_repo_ggufs(repo, client=client)
                chosen = pick_gguf(files, quant, prefer=quant_prefer)
                mmproj_file = pick_mmproj(files)
                if contract.needs_mmproj and mmproj_file is None:
                    raise ValueError(
                        f"family {family!r} requires a vision projector but {repo!r} ships "
                        "no mmproj GGUF — pick a repo that includes one"
                    )

                await publish(
                    channel,
                    TOPIC_STATUS,
                    {
                        "state": "downloading",
                        "repo": repo,
                        "file": chosen.filename,
                        "quant": chosen.quant,
                        "size_bytes": chosen.size_bytes,
                    },
                )
                model_tmp = tmp_dir / "model.gguf"
                await download_file(
                    repo,
                    chosen.filename,
                    model_tmp,
                    client=client,
                    progress=_progress_reporter("download", chosen.filename),
                )
                mmproj_tmp: Path | None = None
                if contract.needs_mmproj and mmproj_file is not None:
                    await publish(
                        channel,
                        TOPIC_STATUS,
                        {"state": "downloading-mmproj", "file": mmproj_file.filename},
                    )
                    mmproj_tmp = tmp_dir / "mmproj.gguf"
                    await download_file(
                        repo,
                        mmproj_file.filename,
                        mmproj_tmp,
                        client=client,
                        progress=_progress_reporter("download-mmproj", mmproj_file.filename),
                    )

            await publish(channel, TOPIC_STATUS, {"state": "registering", "name": name})
            # Hard-link into the canonical entry (same volume, instant), verify, index.
            entry = await asyncio.to_thread(
                store.add_gguf,
                name=name,
                family=family,
                model_gguf=model_tmp,
                mmproj=mmproj_tmp,
                source=f"hf:{repo}:{chosen.quant or chosen.filename}",
                link=True,
            )
            result = await asyncio.to_thread(_register_seed_in_catalog, store, entry, name)
        except BaseException:
            # KEEP the staging dir (its .part) so a retry RESUMES the download
            # instead of restarting from zero. Only a SUCCESS cleans it below.
            raise
        # Success: the blobs are hard-linked into the store; drop the staging dir.
        # (Removing a hard link never touches the registered inode.)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return result


@serving_client.create_function(
    fn_id="serving-seed-hf",
    trigger=inngest.TriggerEvent(event="serving/seed-hf.requested"),
)
async def seed_hf_job(ctx: inngest.Context) -> dict[str, Any]:
    """Seed a model DIRECTLY from the Hugging Face Hub (no Ollama in the path).

    Event ``data``: ``repo`` (e.g. "LiquidAI/LFM2.5-350M-Instruct-GGUF"),
    ``quant`` (e.g. "Q4_K_M"; empty = best available default), ``name``
    (store name; empty = derived from the repo), ``family``, ``channel``,
    ``tenant_id``. Download progress streams on the channel's ``progress`` topic.
    """
    from docie_bench.studio.seed_store import claim_seed_run, complete_seed_run, fail_seed_run

    data = dict(ctx.event.data or {})
    channel = str(data.get("channel") or f"run:{ctx.event.id}")

    # Durable record BEFORE any download work -- see seed_ollama_job's own
    # comment for why. "exists" means a REDELIVERY of an already-completed
    # seed: don't re-download, answer with what's already durable.
    outcome, claimed = claim_seed_run(
        event_id=ctx.event.id,
        channel=channel,
        tenant_id=str(data.get("tenant_id") or "anonymous"),
        kind="hf",
        name=str(data.get("name") or ""),
        reference=str(data["repo"]) if data.get("repo") is not None else None,
    )
    if outcome == "exists":
        # The download is durable, but a replay can land before its
        # publication finished: let that step run (memoized when it did).
        done = claimed.get("result") or {}
        await ctx.step.run("publish-to-repository", lambda: _auto_publish(data, done, channel))
        return done

    await publish(channel, TOPIC_STATUS, {"state": "seeding", "repo": data.get("repo")})
    try:
        result = await ctx.step.run("seed-hf", lambda: _run_seed_hf(data, channel))
    except Exception as exc:  # noqa: BLE001 - log traceback, surface error, re-raise
        logger.exception(
            "seed_hf_job failed (repo=%s name=%s)", data.get("repo"), data.get("name")
        )
        fail_seed_run(event_id=ctx.event.id, error=str(exc))
        await _publish_error_safely(channel, str(exc))
        await asyncio.to_thread(clear_progress, channel)
        raise
    complete_seed_run(event_id=ctx.event.id, result=result)
    # The download is done — drop the pollable progress sidecar so a later poll
    # sees the result, not a stale 100%.
    await asyncio.to_thread(clear_progress, channel)
    await ctx.step.run("publish-to-repository", lambda: _auto_publish(data, result, channel))
    try:
        await publish(channel, TOPIC_RESULT, result)
    except Exception:  # noqa: BLE001 - result is durable; a failed publish must not fail the run
        logger.exception("failed to publish seed result to channel %s", channel)
    return result


def _gc_studio_runs_sync() -> dict[str, int]:
    """Apply the retention policy to the durable Studio run index (blocking)."""
    from docie_bench.studio.store import default_run_store

    store = default_run_store()
    if store.enabled:
        settings = get_settings()
        summary = dict(
            store.gc(
                max_age_days=settings.studio_run_retention_days,
                max_runs=settings.studio_run_retention_max,
                orphan_grace_hours=settings.studio_orphan_grace_hours,
            )
        )
    else:
        logger.info("studio run GC skipped: no DATABASE_URL")
        summary = {"deleted_runs": 0, "deleted_blobs": 0, "retained_runs": 0}
    summary.update(_gc_session_documents_sync())
    summary.update(_gc_agent_runs_sync())
    logger.info("studio run GC: %s", summary)
    return summary


def _judge_models(names: list[str]) -> list[str]:
    """Distinct judge models of the enabled evaluators among ``names``."""
    from docie_bench.studio.evaluator_store import get_evaluator

    models: list[str] = []
    for name in names:
        spec = get_evaluator(name)
        if spec is not None and spec.enabled and spec.model not in models:
            models.append(spec.model)
    return models


def _gc_agent_runs_sync() -> dict[str, int]:
    """Expire agent-run reviews nobody decided, delete their runs, then purge
    runs that were never scored."""
    from docie_bench.review import expire_undecided_agent_reviews
    from docie_bench.studio.agent_run_store import delete_agent_run, purge_expired_runs

    try:
        expired = expire_undecided_agent_reviews()
    except Exception:
        logger.warning("agent review expiry skipped", exc_info=True)
        expired = []
    for run_id in expired:
        delete_agent_run(run_id)
    return {
        "expired_agent_reviews": len(expired),
        "deleted_agent_runs": purge_expired_runs() + len(expired),
    }


def _gc_session_documents_sync() -> dict[str, int]:
    """Prune stale session-scoped docs-search uploads (#296, blocking).

    No client-triggered delete exists — a closed tab or crashed session
    leaves nothing else to reclaim the directory a Playground attachment
    was written into.
    """
    from docie_bench.mcp_session_documents import gc_stale_sessions

    return {"deleted_session_documents": gc_stale_sessions()}


async def _gc_studio_runs() -> dict[str, int]:
    # Blocking DB + filesystem work -> off the event loop (mirrors seed_ollama_job).
    return await asyncio.to_thread(_gc_studio_runs_sync)


@inngest_client.create_function(
    fn_id="studio-runs-gc",
    trigger=inngest.TriggerCron(cron="0 3 * * *"),
)
async def gc_studio_runs_job(ctx: inngest.Context) -> dict[str, int]:
    """Nightly retention sweep for the Studio run index (rows + orphan blobs),
    stale seed-download staging dirs, and stale session-scoped docs-search
    uploads (#296).

    Bounds unbounded run accumulation: deletes runs older than
    ``STUDIO_RUN_RETENTION_DAYS`` or beyond the newest ``STUDIO_RUN_RETENTION_MAX``,
    and prunes any blob no surviving run still references. Idempotent — a second
    sweep with nothing to collect is a no-op.
    """
    return await ctx.step.run("gc-studio-runs", _gc_studio_runs)


@inngest_client.create_function(
    fn_id="agent-run-evaluate",
    trigger=inngest.TriggerEvent(event=AGENT_RUN_EVENT),
    # Judges share deployments with live traffic (one slot by default), so a
    # burst of finished runs is scored a couple at a time, never all at once.
    concurrency=[inngest.Concurrency(limit=2)],
)
async def evaluate_agent_run_job(ctx: inngest.Context) -> dict[str, Any]:
    """Score one captured agent run with the evaluators that sampled it.

    Event ``data``: ``run_id`` and ``evaluators`` (names), as emitted by
    ``evaluators.capture``. Verdicts are stored per evaluator; a fired review
    rule queues one agent-run review carrying every reason.
    """
    from docie_bench.evaluators.runner import evaluate_run

    data = dict(ctx.event.data or {})
    run_id = str(data.get("run_id") or "")
    raw = data.get("evaluators")
    names = [str(n) for n in raw] if isinstance(raw, list) else []
    if not run_id or not names:
        return {"run_id": run_id, "status": "nothing_to_evaluate"}

    # A judge model evicted since the run happened is loaded and waited
    # for, like a cold extraction model, instead of failing every verdict.
    async def _plan() -> list[str]:
        return _judge_models(names)

    models: list[str] = await ctx.step.run("plan-judge-models", _plan)
    for model in models:
        try:
            await _ensure_deployment_live(
                ctx.step,
                {"model_profile": model},
                f"agent-run:{run_id}",
                step_prefix=f"{model}:",
            )
        except TimeoutError:
            logger.warning("judge model %s did not load; its verdicts will fail", model)

    async def _evaluate() -> dict[str, Any]:
        async with httpx.AsyncClient() as client:
            return await evaluate_run(run_id, names, client=client)

    return await ctx.step.run("evaluate", _evaluate)


# --------------------------------------------------------------------- roles
# P1 (design doc §0.1): the compose topology splits the old `worker` into a
# dedicated single-replica `serving` service (owns every function that spawns
# or kills a runtime process, plus the background reconciler) and a freely
# scaled `worker` service (extraction/benchmark/GC — replica-safe, never
# spawns a runtime). Routing is load-bearing, and per the Inngest Connect
# contract it requires TWO app ids, not one app with per-role subsets: every
# worker sync (Connect handshake) registers its function list as the app's
# authoritative set, so two fleets syncing DISJOINT sets under one app id
# would overwrite each other's registration on every (re)connect — functions
# flap between registered and archived, and a `serving/*` event may fire
# while its function is deregistered. Hence:
#   * `worker_functions`  are created on `inngest_client`  (app `docie-studio`)
#   * `serving_functions` are created on `serving_client`  (app `docie-serving`)
# Events still reach their handlers: event delivery routes by event NAME
# within the environment, not by app, so `serving/*` events fired from the
# api or a worker land on the serving app's functions unchanged.
# Seed lives on `serving` too: it writes multi-GB blobs into the store the
# serving service deploys from, and keeping every store/lifecycle writer on
# the single replica keeps the write topology trivial.
from docie_bench.platform.workflows.inngest_functions import workflow_functions  # noqa: E402
from docie_bench.platform.security.retention_functions import retention_functions  # noqa: E402

worker_functions = [
    extract_document,
    batch_extract_job,
    run_benchmark_job,
    gc_studio_runs_job,
    evaluate_agent_run_job,
    workflow_triggers_poll_job,
    *workflow_functions,
    workflow_schedules_tick_job,
    *retention_functions,
]

serving_functions = [
    deploy_model_job,
    seed_ollama_job,
    seed_hf_job,
    delete_deployment_job,
    load_deployment_job,
    unload_deployment_job,
    repair_deployment_job,
    reconfigure_deployment_job,
    pin_deployment_job,
]

from docie_bench.platform.documents.batch_functions import batch_functions  # noqa: E402

worker_functions.extend(batch_functions)

# Single-process default (local dev without the compose split): everything.
functions = [*worker_functions, *serving_functions]


def functions_for_role(role: str | None) -> list[Any]:
    """The function set for a ``DOCIE_WORKER_ROLE`` (see worker.py)."""
    normalized = (role or "all").strip().lower()
    if normalized == "serving":
        return list(serving_functions)
    if normalized == "worker":
        return list(worker_functions)
    if normalized in {"all", ""}:
        return list(functions)
    raise ValueError(
        f"unknown DOCIE_WORKER_ROLE {role!r}: expected 'serving', 'worker', or 'all'"
    )


def apps_for_role(role: str | None) -> list[tuple[Any, list[Any]]]:
    """The ``(client, functions)`` app registrations for a role.

    This is what ``connect()`` consumes. Each app id always carries its FULL
    function set (never a subset), so no two processes can ever sync different
    function lists for the same app — the flapping-registration failure mode
    the two-app split exists to prevent. The ``all`` dev role registers BOTH
    apps over the one connection (the SDK's `connect` is multi-app by design).
    """
    normalized = (role or "all").strip().lower()
    if normalized == "serving":
        return [(serving_client, list(serving_functions))]
    if normalized == "worker":
        return [(inngest_client, list(worker_functions))]
    if normalized in {"all", ""}:
        return [
            (inngest_client, list(worker_functions)),
            (serving_client, list(serving_functions)),
        ]
    raise ValueError(
        f"unknown DOCIE_WORKER_ROLE {role!r}: expected 'serving', 'worker', or 'all'"
    )


__all__ = [
    "functions",
    "worker_functions",
    "serving_functions",
    "functions_for_role",
    "apps_for_role",
    "extract_document",
    "batch_extract_job",
    "run_benchmark_job",
    "deploy_model_job",
    "seed_ollama_job",
    "seed_hf_job",
    "delete_deployment_job",
    "load_deployment_job",
    "unload_deployment_job",
    "repair_deployment_job",
    "reconfigure_deployment_job",
    "pin_deployment_job",
    "gc_studio_runs_job",
    "benchmark_idempotency_key",
    "LOAD_EVENT",
    "UNLOAD_EVENT",
    "REPAIR_EVENT",
    "RECONFIGURE_EVENT",
    "PIN_EVENT",
]
