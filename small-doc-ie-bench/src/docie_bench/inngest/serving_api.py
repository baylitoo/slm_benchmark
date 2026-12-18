"""Serving endpoints for the DocIE Studio Deploy tab.

Thin wrappers over ``ControlPlane`` (the same facade the ``docie`` CLI drives),
reading the shared serving home (``DOCIE_SERVING_HOME``, a named volume mounted
on ``api``, ``serving`` and ``worker``). Quick reads live here as plain HTTP;
mutations are Inngest events handled by the single-replica ``serving`` service
(*deploy* via ``studio_api.py``; *delete* via ``DELETE /deployments/{name}``
below, which fires ``serving/delete.requested``).

Liveness (PR-1): the api process still cannot see the serving container's PID
namespace, but it no longer needs to — ``/deployments`` overlays the OBSERVED
state (phase/rss/health) the in-``serving`` reconciler publishes to Postgres
every cycle, degrading to the (reconciler-refreshed) ``deployments.json`` view
when the database is down.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import inngest
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from docie_bench import authz
from docie_bench.inngest.client import inngest_client, send_or_503
from docie_bench.security import TenantDependency
from docie_bench.serving.control_plane import ControlPlane
from docie_bench.serving.failure import classify_failure
from docie_bench.serving.node_liveness import (
    SNAPSHOT_STALE_FLOOR_S as _SNAPSHOT_STALE_FLOOR_S,
)
from docie_bench.serving.node_liveness import (
    SNAPSHOT_STALE_INTERVALS as _SNAPSHOT_STALE_INTERVALS,
)
from docie_bench.serving.node_liveness import (
    reconcile_interval_s,
    snapshot_age_s,
    snapshot_stale_after_s,
)
from docie_bench.serving.paths import deployment_log_path, model_store_root, serving_home
from docie_bench.settings import get_settings

logger = logging.getLogger("docie_bench.inngest.serving_api")

router = APIRouter(prefix="/v1/serving", tags=["serving"])

# Domain "not found" marker. The Studio treats a BARE 404/501 as "endpoint not
# built on this backend" and swallows the detail; this header tells it the
# route exists and the detail is a real, user-relevant answer ("deployment 'x'
# not found"), so typos and races stop rendering as "endpoint unavailable".
_DOMAIN_404 = {"X-Docie-Error": "not_found"}

DELETE_EVENT = "serving/delete.requested"
LOAD_EVENT = "serving/load.requested"
UNLOAD_EVENT = "serving/unload.requested"
REPAIR_EVENT = "serving/repair.requested"
RECONFIGURE_EVENT = "serving/reconfigure.requested"
PIN_EVENT = "serving/pin.requested"
# Scaling reuses the ordinary single-deploy job (deploy_model_job) — the scale
# endpoint just fans out one deploy event per new replica name.
DEPLOY_EVENT = "serving/deploy.requested"

# The snapshot-staleness gate now lives in serving/node_liveness.py, so the
# router can apply the SAME definition of "this node is still reporting" when
# deciding whether its placements should keep receiving traffic (#531). Two
# definitions of reporting would drift, and the capacity view and the router
# disagreeing about whether a node is alive is the worst version of that.
# Re-exported under the original names: these are this module's public surface.
SNAPSHOT_STALE_FLOOR_S = _SNAPSHOT_STALE_FLOOR_S
SNAPSHOT_STALE_INTERVALS = _SNAPSHOT_STALE_INTERVALS
_reconcile_interval_s = reconcile_interval_s
_snapshot_age_s = snapshot_age_s


def _gate_snapshot_staleness(
    snapshot: dict[str, Any] | None, *, now: dt.datetime | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """(snapshot or None, staleness detail): drop a snapshot too old to trust.

    A snapshot older than ``snapshot_stale_after_s()`` (default 3x the
    reconcile interval, floored at 30s) means the serving reconciler stopped
    publishing — the number describes a dead past, so it degrades to the SAME
    honest "observed unavailable" state as never-published, with a detail
    saying how old the last measurement is. An unparseable/missing
    ``updated_at`` fails open (treated as fresh): the stamp is always written
    by ``publish_node_snapshot``, and refusing to serve over a formatting
    quirk would be a false outage.
    """
    if snapshot is None:
        return None, None
    age = _snapshot_age_s(snapshot, now=now)
    threshold = snapshot_stale_after_s()
    if age is not None and age > threshold:
        return None, (
            f"capacity measurement is stale: last published {age:.0f}s ago "
            f"(threshold {threshold:.0f}s) — is the serving service still running?"
        )
    return snapshot, None


def _control_plane() -> ControlPlane:
    # NOT cached: deployment/registry state is owned and written by the *worker*
    # (deploy jobs); this API is a read-only viewer over the shared on-disk state
    # (DOCIE_SERVING_HOME). A cached ControlPlane holds a PersistentSupervisor that
    # loads deployments.json once at construction and never reloads, so the Deploy
    # tab would show a stale snapshot from the API's first read until it restarts.
    # from_defaults() only reads state (no _save), so rebuilding per request is a
    # cheap, always-fresh view.
    return ControlPlane.from_defaults()


@router.get("/models")
async def list_models() -> Any:
    return await _control_plane().list_models()


@router.get("/runtimes")
async def list_runtimes() -> Any:
    return await _control_plane().list_runtimes()


def _observed_placements() -> dict[str, dict[str, Any]] | None:
    """The reconciler-published observed rows, keyed by name (None = DB down).

    Best-effort: with no DATABASE_URL (or a DB hiccup) the Board degrades to
    the fresh-but-lean ``deployments.json`` view — which the reconciler also
    keeps de-staled via its per-cycle ``_save()`` — so Postgres is NOT required
    to kill liveness staleness (design doc fix #8), only for RSS/phase.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        return {row["name"]: row for row in ModelCatalog().list_placements()}
    except CatalogUnavailableError:
        return None
    except Exception:  # noqa: BLE001 - a DB hiccup must not 500 the Board
        return None


# A node row can exist before that node has ever measured anything: staging a
# desired-state deploy for a node that has not started creates one so the
# generation counter has somewhere to live (#534). Its capacity numbers are
# zeroes with source="unreported", and anything that PRICES capacity has to
# skip it -- a zero-capacity node reads as "no room", and merely counting it
# made a single-node stack look like a fleet and withhold sizing entirely.
_UNREPORTED_CAPACITY = "unreported"


def _capacity_reporting(snapshots: object) -> list[dict[str, Any]]:
    """Only the nodes that have actually measured their capacity."""
    if not isinstance(snapshots, (list, tuple)):
        return []
    return [
        row
        for row in snapshots
        if isinstance(row, dict) and row.get("source") != _UNREPORTED_CAPACITY
    ]


def _nodes_that_stopped_reporting() -> frozenset[str]:
    """Nodes whose capacity snapshot has gone stale (best-effort)."""
    from docie_bench.serving.catalog import ModelCatalog
    from docie_bench.serving.node_liveness import stale_node_ids

    try:
        return stale_node_ids(ModelCatalog().list_node_snapshots())
    except Exception:  # noqa: BLE001 - attribution must not 500 the Board
        return frozenset()


def _drained_nodes() -> frozenset[str]:
    """Nodes an operator drained (best-effort)."""
    from docie_bench.serving.catalog import ModelCatalog
    from docie_bench.serving.placement_resolver import _drained_node_ids

    try:
        return _drained_node_ids(list(ModelCatalog().list_node_snapshots()))
    except Exception:  # noqa: BLE001 - attribution must not 500 the Board
        return frozenset()


def _endpoint_port(endpoint: object) -> int | None:
    """The port of an advertised endpoint (``http://host:8088/v1``), if any."""
    try:
        return urllib.parse.urlsplit(str(endpoint or "")).port
    except ValueError:
        return None


def _records_for_other_nodes(
    local: list[Any], observed: dict[str, dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Catalog-derived records for deployments this process has no file for.

    The api reads one node's ``deployments.json`` -- the shared `serving-state`
    volume -- so every deployment on another machine is simply absent from its
    listing, presented as though the fleet were that one node (#562). These
    rows fill that gap from ``model_placement``, which carries the owner since
    #530.

    Deliberately partial and marked as such. A placement row has no desired
    state, restart policy or pin -- those live in the owning node's file, and
    publishing them is the phase-2 desired-state work (#534). What it does
    carry is enough to show the deployment exists, where it is, what state it
    is in and how it is behaving, which beats omitting it.
    """
    if not observed:
        return []
    from docie_bench.serving.reconciler import RUNTIME_BY_ENGINE

    known = {
        str((record.get("spec") or {}).get("name") or "")
        for record in local
        if isinstance(record, dict)
    }
    remote: list[dict[str, Any]] = []
    for name, row in sorted(observed.items()):
        if name in known:
            continue
        remote.append(
            {
                "spec": {
                    "name": name,
                    # model_name is the launch alias for a store deploy, which
                    # is what groups replicas (`_replica_base`).
                    "launch": {
                        "alias": row.get("model_name") or name,
                        "model": row.get("model_name"),
                        "runtime": RUNTIME_BY_ENGINE.get(str(row.get("engine") or "")),
                        "port": _endpoint_port(row.get("endpoint")),
                        # The owner's launch settings, so the edit form opens
                        # prefilled for a row this process has no file for.
                        "context_length": row.get("context_length"),
                        "max_tokens": row.get("max_tokens"),
                    },
                },
                "state": row.get("state"),
                "endpoint": row.get("endpoint"),
                "last_error": row.get("last_error"),
                "node_id": row.get("node_id"),
                # ``evicted`` is the owner's idle unload (activation managed),
                # ``cold`` a manual stop; a request may reload only the first.
                "activation": "managed" if row.get("phase") == "evicted" else None,
                "pinned": bool(row.get("pinned")),
                # The UI needs to know this record is a catalog projection and
                # not the owning node's own record, so it does not offer
                # actions that need the file it does not have.
                "record_source": "catalog",
            }
        )
    return remote


def _replica_base(record: dict[str, Any]) -> str | None:
    """The routable base a record belongs to: the launch ``--alias`` (shared by
    every replica of a scaled store model), falling back to the record name."""
    spec = record.get("spec") or {}
    launch = spec.get("launch") or {}
    base = launch.get("alias") or spec.get("name")
    return str(base) if base else None


@router.get("/deployments")
async def list_deployments() -> Any:
    """Deployment records with their live observed state.

    Each record carries an ``observed`` object (phase / pid / rss_bytes /
    health_ok / last_probe_at / last_error / endpoint), refreshed every
    cycle — ``None`` per record when no observation has been published yet,
    and ``observed_available: false`` on all records when the observed state
    is unreachable (desired state only).

    Replicas: each record also carries ``replica_group`` (the shared launch
    alias its requests are load-balanced behind) and ``replicas`` (how many
    records share that group right now). Derived from the records, never
    stored — no schema migration.
    """
    records = await _control_plane().list_deployments()
    observed = _observed_placements()
    if not isinstance(records, list):
        return records
    # Deployments owned by OTHER nodes, which this process has no file for
    # (#562). Without this the listing silently presents one node's disk as the
    # whole fleet; a missing deployment is worse than a partial one.
    records.extend(_records_for_other_nodes(records, observed))
    stale_nodes = _nodes_that_stopped_reporting()
    drained_nodes = _drained_nodes()
    group_sizes: dict[str, int] = {}
    for record in records:
        if isinstance(record, dict) and (base := _replica_base(record)):
            group_sizes[base] = group_sizes.get(base, 0) + 1
    for record in records:
        if not isinstance(record, dict):
            continue
        spec = record.get("spec") or {}
        name = spec.get("name")
        record["observed_available"] = observed is not None
        obs = observed.get(name) if observed and name else None
        record["observed"] = obs
        # Which node runs this, and whether that node is still reporting. Both
        # come from the catalog, so a locally-read record gets attributed too
        # rather than being implicitly "here".
        record.setdefault("node_id", (obs or {}).get("node_id"))
        record.setdefault("record_source", "node")
        node_id = record.get("node_id")
        record["node_reporting"] = not (node_id and node_id in stale_nodes)
        record["node_drained"] = bool(node_id and node_id in drained_nodes)
        base = _replica_base(record)
        record["replica_group"] = base
        record["replicas"] = group_sizes.get(base, 1) if base else 1
        # Derived, not stored (no migration): the published last_error already
        # carries the killing signal (OOM) and the fit-check reason. The
        # observed row's last_error is the superset (the reconciler appends the
        # withheld-restart reason to it), so prefer it over the raw record's.
        last_error = (obs or {}).get("last_error") or record.get("last_error")
        record["failure_kind"] = classify_failure(record.get("state"), last_error)
    _attach_node_requests(records)
    return records


def _attach_node_requests(records: list[Any]) -> None:
    """The newest queued action per deployment (#590), so a row shows an
    action that is pending on its node, or why it failed."""
    from docie_bench.serving.catalog import ModelCatalog

    names = [
        str((r.get("spec") or {}).get("name") or "")
        for r in records
        if isinstance(r, dict)
    ]
    try:
        catalog = ModelCatalog()
        catalog.expire_node_requests(NODE_REQUEST_TTL_S)
        latest = catalog.latest_node_requests([n for n in names if n])
    except Exception:  # noqa: BLE001 - the listing must not depend on it
        return
    for record in records:
        if isinstance(record, dict):
            name = str((record.get("spec") or {}).get("name") or "")
            if name in latest:
                record["node_request"] = latest[name]


# The api NEVER measures RAM itself: a psutil call in this process would
# describe the api container's cgroup, not the serving node's. Numbers come
# from the ``serving_node`` row the in-``serving`` reconciler publishes every
# cycle. Auth: the whole serving router is mounted behind tenant_guard
# (api.py); reads and mutations alike require a key.
@router.get("/resources")
async def serving_resources(node_id: str | None = None) -> dict[str, Any]:
    """Node RAM snapshot + per-deployment memory usage (read-only).

    Serves the last published node measurement, taken inside the serving
    container (cgroup-v2 first; ``source: "cgroup" | "vm"`` flags a soft VM
    fallback). Degrades honestly: ``observed_available: false`` plus a
    ``detail`` reason when the measurement is missing, stale, or the
    database is unreachable — never a stale or locally-measured number.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    node: dict[str, Any] | None = None
    deployments: list[dict[str, Any]] = []
    detail: str | None = None
    node_count = 0
    node_ids: list[str] = []
    try:
        catalog = ModelCatalog()
        # Every node that has published, newest measurement first. Reading the
        # list rather than "the" snapshot is what keeps this view honest once a
        # second node reports: it describes ONE machine, and says which.
        # Capacity-bearing nodes only: a node staged by a desired-state write
        # has published no measurement, so counting it here would claim the
        # fleet has capacity nobody has measured.
        snapshots = _capacity_reporting(catalog.list_node_snapshots())
        node_count = len(snapshots)
        node_ids = sorted({str(row.get("node_id") or "") for row in snapshots} - {""})
        shown = (
            next((row for row in snapshots if row.get("node_id") == node_id), None)
            if node_id is not None
            else (snapshots[0] if snapshots else None)
        )
        if shown is None:
            detail = (
                f"serving node {node_id!r} has not published a capacity measurement"
                if node_id is not None
                else "no capacity measurement published yet — is the serving "
                "service running?"
            )
        else:
            node, detail = _gate_snapshot_staleness(shown)
            if node is not None and node_count > 1:
                detail = (
                    f"showing node {node['node_id']}; {node_count} nodes are "
                    f"publishing capacity — these numbers describe that one "
                    f"node, not the fleet total"
                )
        placements = list(catalog.list_placements())
        if shown is not None and shown.get("node_id"):
            # Only the shown node's RSS belongs next to its totals.
            placements = _placements_on(
                str(shown["node_id"]), placements, sole_node=node_count == 1
            )
        deployments = [
            {
                "name": placement["name"],
                "node_id": placement.get("node_id"),
                "rss_bytes": placement["rss_bytes"],
                "phase": placement["phase"],
            }
            for placement in placements
        ]
    except CatalogUnavailableError:
        detail = "observed state unavailable: DATABASE_URL is not configured"
    except Exception:  # noqa: BLE001 - a DB hiccup must not 500 the Board
        detail = "observed state unavailable: database error"
    return {
        "observed_available": node is not None,
        "source": node["source"] if node is not None else None,
        "node": node,
        # How many nodes published a snapshot, so the UI can show that `node`
        # is one of several instead of implying it is the whole capacity.
        "node_count": node_count,
        "nodes": node_ids,
        "deployments": deployments,
        "detail": detail,
    }


class WhatIfPlanItem(BaseModel):
    """One staged line of a hypothetical deployment mix."""

    model: str
    instances: int = Field(default=1, ge=1, le=1000)
    context_length: int | None = Field(default=None, ge=1, le=1_048_576)


class WhatIfRequest(BaseModel):
    plan: list[WhatIfPlanItem] = Field(min_length=1, max_length=100)
    # Call-level (not per-item): mirrors compute_whatif's own n_parallel
    # parameter, which prices every row in the plan under the same llama-server
    # slot count (#248/#321) rather than per-row.
    n_parallel: int = Field(default=1, ge=1, le=32)
    # Price against this node; omitted with several nodes = the first admitting one.
    node_id: str | None = None


def _placements_on(
    node_id: str, placements: list[dict[str, Any]], *, sole_node: bool
) -> list[dict[str, Any]]:
    """The placements one node owns; unattributed rows count only on a sole node."""
    return [
        row
        for row in placements
        if str(row.get("node_id") or "") == node_id
        or (sole_node and not row.get("node_id"))
    ]


def _capacity_node_ids() -> list[str]:
    """Ids of the nodes that published a capacity measurement.

    Fresh, admitting nodes first, then by id, so a default pick is one that
    can actually be priced.
    """
    from docie_bench.serving.catalog import ModelCatalog
    from docie_bench.serving.node_liveness import stale_node_ids

    try:
        snapshots = _capacity_reporting(ModelCatalog().list_node_snapshots())
    except Exception:  # noqa: BLE001 - the selector degrades, never 500s
        return []
    stale = stale_node_ids(snapshots)
    drained = {str(row.get("node_id") or "") for row in snapshots if row.get("drained_at")}
    ids = {str(row.get("node_id") or "") for row in snapshots} - {""}
    return sorted(ids, key=lambda node: (node in stale or node in drained, node))


def _sizing_inputs(node_id: str | None = None) -> tuple[
    list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]], str | None
]:
    """(models, snapshot, placements, degradation detail) for the sizing engine.

    ``node_id`` prices that one node: its snapshot and only the placements it
    owns, so another node's running or loading instances never shrink it.

    All three inputs come from the observed Postgres surface the reconciler
    publishes (design doc §3) — the api never measures locally. A missing
    database degrades to empty inputs + a reason; a missing OR stale snapshot
    (staleness gate above) keeps the store list (footprints still price) and
    lets the engine mark fits unknown — never a fit computed against a dead
    reconciler's last number.

    With several nodes publishing, the snapshot is likewise withheld: a fit
    priced against one arbitrary node's free RAM is the guess #529 removes, and
    it would refuse a plan that fits elsewhere in the fleet. Pricing resumes
    once a deploy names its target node (placement ownership, #527 §5.C).
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        catalog = ModelCatalog()
        models = catalog.list()
        snapshots = _capacity_reporting(catalog.list_node_snapshots())
        placements = list(catalog.list_placements())
    except CatalogUnavailableError:
        return [], None, [], "observed state unavailable: DATABASE_URL is not configured"
    except Exception:  # noqa: BLE001 - a DB hiccup must not 500 the Sizing tab
        return [], None, [], "observed state unavailable: database error"
    if node_id is not None:
        target = next(
            (row for row in snapshots if str(row.get("node_id") or "") == node_id), None
        )
        if target is None:
            return (
                models,
                None,
                [],
                f"serving node {node_id!r} has not published a capacity measurement",
            )
        target, detail = _gate_snapshot_staleness(target)
        return (
            models,
            target,
            _placements_on(node_id, placements, sole_node=len(snapshots) == 1),
            detail,
        )
    if len(snapshots) > 1:
        return (
            models,
            None,
            placements,
            f"{len(snapshots)} serving nodes are publishing capacity; a fit "
            f"cannot be priced against one of them without knowing which node "
            f"a deploy would land on",
        )
    snapshot = snapshots[0] if snapshots else None
    if snapshot is None:
        return (
            models,
            None,
            placements,
            "no capacity measurement published yet — is the serving service running?",
        )
    sole = str(snapshot.get("node_id") or "")
    snapshot, detail = _gate_snapshot_staleness(snapshot)
    if sole:
        placements = _placements_on(sole, placements, sole_node=True)
    return models, snapshot, placements, detail


def _drain_state(snapshot: dict[str, Any], live_owned: int) -> str:
    """``admitting`` | ``draining`` | ``drained`` for one node row.

    ``draining`` and ``drained`` are separated because an operator waiting on a
    machine needs to know which one they are in: draining means requests are
    still finishing on it and nothing new is being admitted, drained means it
    has released everything. Collapsing them would make a drain look either
    instant (and wrong) or stuck.

    ``live_owned`` counts placements with a LIVE endpoint, not placement rows.
    A drain stops runtimes, and a stop RETAINS the row with ``endpoint=""``
    (``catalog.mark_placement_stopped`` -- deletion is ``remove``'s job alone).
    Counting rows therefore left a fully drained node reading ``draining``
    forever, since the only thing that removed a row was deleting the
    deployment: the state an operator and any automated caller are waiting for
    was unreachable by draining.
    """
    if not snapshot.get("drained_at"):
        return "admitting"
    return "drained" if live_owned == 0 else "draining"


def _models_losing_last_placement(
    node_id: str, placements: list[dict[str, Any]], already_drained: set[str]
) -> list[str]:
    """Models whose only live placement is on ``node_id``.

    The pre-flight for a drain, in the spirit of the three refusals on the
    targeted-deploy path: the operator is told what the drain costs BEFORE it
    happens rather than discovering it from failing requests. Nodes already
    drained do not count as somewhere else to route, since routing excludes
    them too.

    Uses the router's own liveness predicate rather than a second opinion about
    what "live" means -- a pre-flight that disagreed with routing would warn
    about the wrong models.
    """
    from docie_bench.serving.placement_resolver import _placement_is_live

    live_elsewhere: set[str] = set()
    on_this_node: set[str] = set()
    for row in placements:
        model = str(row.get("model_name") or row.get("name") or "")
        if not model or not _placement_is_live(row):
            continue
        owner = str(row.get("node_id") or "")
        if owner == node_id:
            on_this_node.add(model)
        elif owner not in already_drained:
            live_elsewhere.add(model)
    return sorted(on_this_node - live_elsewhere)


class NodeDrainRequest(BaseModel):
    """Body of a drain request."""

    # Draining the last node serving a model takes that model offline, because
    # routing excludes a drained node even when it holds the only replica
    # (serving/drain.py explains why that is the right behaviour). The refusal
    # is overridable rather than absolute: taking a machine out even at the
    # cost of a model is a legitimate thing to want, and only the operator
    # knows whether it is.
    acknowledge_outage: bool = False


@router.post("/nodes/{node_id}/drain")
async def drain_node(
    node_id: str, payload: NodeDrainRequest, tenant: TenantDependency
) -> dict[str, Any]:
    """Take ``node_id`` out of the rotation (#536).

    Two effects with different timings, and the response says so because an
    operator watching the Fleet page will otherwise read the first as the
    whole thing:

    * Routing excludes the node's placements immediately. Central,
      unconditional, and needs nothing from the node itself -- it works on a
      machine that is already unreachable.
    * The node stops its runtimes after a grace period measured from the drain,
      long enough for requests admitted just before it to finish. That half
      runs on the node, so it needs the node's reconciler to be alive and
      converging.
    """
    _require_fleet_manager(tenant)
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        catalog = ModelCatalog()
        snapshots = list(catalog.list_node_snapshots())
        placements = list(catalog.list_placements())
    except CatalogUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "draining a node needs the model catalog, which is not "
                "configured (DATABASE_URL). A single-node deployment has no "
                "rotation to drain from"
            ),
        ) from exc

    known = {str(row.get("node_id") or "") for row in snapshots}
    if node_id not in known:
        raise HTTPException(
            status_code=404,
            detail=(
                f"no serving node {node_id!r} is known; known nodes: "
                f"{sorted(name for name in known if name) or 'none'}"
            ),
        )
    already = {
        str(row.get("node_id") or "") for row in snapshots if row.get("drained_at")
    }
    stranded = _models_losing_last_placement(node_id, placements, already)
    if stranded and not payload.acknowledge_outage:
        raise HTTPException(
            status_code=409,
            detail=(
                f"draining {node_id!r} would take {len(stranded)} model(s) "
                f"offline, because this node holds their only live placement: "
                f"{', '.join(stranded)}. Deploy them on another node first, or "
                f"repeat with acknowledge_outage=true to drain anyway"
            ),
        )
    result = catalog.set_node_drain(node_id, drained=True)
    return {
        **result,
        "models_offline": stranded,
        "detail": (
            f"node {node_id!r} is out of the routing rotation as of now; its "
            f"runtimes stop once in-flight requests have had their grace period"
        ),
    }


@router.post("/nodes/{node_id}/resume")
async def resume_node(node_id: str, tenant: TenantDependency) -> dict[str, Any]:
    """Admit ``node_id`` again, undoing a drain (#536).

    Routing picks it back up on the next resolution. Deployments its reconciler
    stopped are restored from the working set the drain recorded, on the node's
    next cycle, rather than needing a redeploy.

    NOT by convergence, though it reads as if it should be. A drain stops
    through ``supervisor.stop``, which keeps the record -- so the deployment is
    still present locally and a desired row saying ``running`` produces no
    start. The restore is the drain's own inverse; see
    :mod:`docie_bench.serving.drain_working_set`.

    One thing this cannot promise: the node must be converging. A resume on a
    node whose reconciler is down, or whose ``DOCIE_SERVING_DESIRED_APPLY`` is
    off, puts the node back in the rotation with its runtimes still stopped --
    the same asymmetry the drain has, in the other direction.
    """
    _require_fleet_manager(tenant)
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        catalog = ModelCatalog()
        known = {
            str(row.get("node_id") or "") for row in catalog.list_node_snapshots()
        }
    except CatalogUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="resuming a node needs the model catalog (DATABASE_URL)",
        ) from exc
    if node_id not in known:
        raise HTTPException(
            status_code=404,
            detail=(
                f"no serving node {node_id!r} is known; known nodes: "
                f"{sorted(name for name in known if name) or 'none'}"
            ),
        )
    result = catalog.set_node_drain(node_id, drained=False)
    return {
        **result,
        "detail": (
            f"node {node_id!r} is admitting again; its reconciler restores the "
            f"deployments it stopped on its next cycle"
        ),
    }


class NodeBudgetRequest(BaseModel):
    """Body of a memory-budget write."""

    # None CLEARS the override, which is not a budget of zero: the node falls
    # back to its bootstrap setting and then to its kernel ceiling. Zero is
    # refused by the catalog, because a budget of nothing refuses every load
    # and nobody means that by typing it.
    budget_bytes: int | None = None
    # The version the caller read. None means "no budget has ever been set for
    # this node". A mismatch is a 409 rather than an overwrite: two operators
    # editing one node's share of a shared host must not interleave, and the
    # loser needs to see the number that actually won before deciding again.
    expected_version: int | None = None


@router.post("/nodes/{node_id}/budget")
async def set_node_budget(
    node_id: str, payload: NodeBudgetRequest, tenant: TenantDependency
) -> dict[str, Any]:
    """Set or clear ``node_id``'s soft memory budget (#539).

    Reaches the node's next sizing decision without a redeploy and without
    unloading anything -- the budget is read fresh at decision time through
    ``resources.configured_budget_bytes``, so there is no restart to wait for.

    LOWERING IT BELOW CURRENT USAGE REFUSES NEW LOADS AND UNLOADS NOTHING.
    Admission already evicts LRU victims to cover a deficit, so simply
    shrinking the denominator would have made eviction the behaviour -- typing
    a smaller number would cost a cold start on whatever got unloaded next.
    ``FitDecision.over_budget`` short-circuits before that path instead. The
    node reports the overage and keeps serving what it has.

    Operator tier only. A Studio-issued client key calls the serving surfaces;
    it must not be able to shrink a node's share of a shared host and refuse
    everybody's loads. (Drain and resume currently require only
    authentication, which is a weaker gate for a more disruptive action --
    worth aligning, as its own change rather than silently here.)
    """
    from docie_bench.serving.catalog import (
        CatalogUnavailableError,
        ModelCatalog,
        NodeBudgetConflictError,
    )

    if not authz.decide(tenant, "fleet:write", legacy=tenant.operator):
        raise HTTPException(
            status_code=403,
            detail=(
                "setting a node's memory budget needs an operator key (the "
                "env-configured API_KEYS tier), not a Studio-issued key"
            ),
        )
    try:
        result = ModelCatalog().set_node_budget(
            node_id,
            budget_bytes=payload.budget_bytes,
            expected_version=payload.expected_version,
            # Truncated to the column, and a tenant id rather than a key: the
            # question this answers is "who changed it", and a key can be
            # rotated out from under the answer.
            actor=tenant.tenant_id[:128],
        )
    except CatalogUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "a per-node memory budget is stored in the model catalog, "
                "which is not configured (DATABASE_URL). A single-node stack "
                "uses DOCIE_SERVING_MEM_BUDGET on the node instead"
            ),
        ) from exc
    except NodeBudgetConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        **result,
        "detail": (
            f"node {node_id!r} sizes against this budget from its next "
            f"decision; nothing was unloaded. An over-budget node refuses new "
            f"loads and keeps serving what it holds"
            if payload.budget_bytes is not None
            else f"node {node_id!r} has no budget override: it falls back to "
            f"its own DOCIE_SERVING_MEM_BUDGET, then to its cgroup ceiling"
        ),
    }


@router.get("/nodes")
async def serving_nodes() -> dict[str, Any]:
    """Every serving node that has a row, with its capacity and what it holds.

    The fleet view. ``/resources`` answers "how much room is there", which is a
    question about ONE node and is what the sizing engine consumes; this answers
    "what is the fleet", which no endpoint could previously report -- the
    per-node rows existed in ``serving_node`` and nothing exposed them.

    Deliberately includes nodes that have never reported capacity. A node can
    have a row before it first publishes (desired state staged for a machine
    that has not started yet), and hiding it would make the one case an
    operator most needs to see -- a node that is expected but silent --
    indistinguishable from a node that does not exist. Such a row carries
    ``reporting: false`` and ``source: "unreported"``, and the capacity numbers
    are zeroes that no reader should price against.

    ``reporting`` is the same staleness rule the router uses to demote a node's
    placements, so the Studio and the routing layer cannot disagree about which
    nodes are alive.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.node_liveness import snapshot_stale_after_s
    from docie_bench.serving.placement_resolver import _placement_is_live

    try:
        catalog = ModelCatalog()
        snapshots = list(catalog.list_node_snapshots())
        placements = list(catalog.list_placements())
    except CatalogUnavailableError:
        return {
            "nodes": [],
            "observed_available": False,
            "detail": "observed state unavailable: DATABASE_URL is not configured",
        }
    except Exception:  # noqa: BLE001 - a DB hiccup must not 500 the fleet view
        return {
            "nodes": [],
            "observed_available": False,
            "detail": "observed state unavailable: database error",
        }

    stale = _nodes_that_stopped_reporting()
    # Two counts, because two questions. "How many deployments does this node
    # hold" includes the stopped ones -- their records, ports and placements
    # are still this node's, and a Fleet page that hid them would under-report
    # what a machine is responsible for. "Has it released everything" is about
    # runtimes, so it counts only rows with a live endpoint.
    owned: dict[str, int] = {}
    live_owned: dict[str, int] = {}
    for row in placements:
        node_id = str(row.get("node_id") or "")
        if not node_id:
            continue
        owned[node_id] = owned.get(node_id, 0) + 1
        if _placement_is_live(row):
            live_owned[node_id] = live_owned.get(node_id, 0) + 1

    nodes: list[dict[str, Any]] = []
    for snapshot in snapshots:
        node_id = str(snapshot.get("node_id") or "")
        if not node_id:
            continue
        unreported = snapshot.get("source") == _UNREPORTED_CAPACITY
        nodes.append(
            {
                **snapshot,
                # False when this node published before and has stopped, and
                # when it has never published at all -- the UI distinguishes
                # those two by `source`, which is the honest signal.
                "reporting": not (unreported or node_id in stale),
                "never_reported": unreported,
                # A row created for desired state carries a timestamp -- its
                # OWN creation time, not a measurement. Reporting that as an
                # age would read as "last seen 2s ago" for a machine that has
                # never been seen at all, so an absent measurement has no age.
                "age_s": None if unreported else _snapshot_age_s(snapshot),
                # How many placements name this node as their owner. Counted
                # here rather than in the UI so one definition of ownership
                # serves every reader.
                "deployments": owned.get(node_id, 0),
                # Of those, how many are actually serving. The difference is
                # the stopped ones, which keep their row and their port
                # reservation: a node showing 3 and 0 is holding three
                # deployments and running none.
                "deployments_live": live_owned.get(node_id, 0),
                # Derived from what is observable centrally, NOT from the
                # node's grace period: that is computed on the node from its
                # own deployments' request timeouts, and guessing it here would
                # show "drained" while the machine is still finishing work.
                # "The node reports empty" is the acceptance criterion, which
                # is the LIVE count -- a stopped deployment keeps its row.
                "drain_state": _drain_state(snapshot, live_owned.get(node_id, 0)),
            }
        )
    nodes.sort(key=lambda row: str(row.get("node_id") or ""))
    return {
        "nodes": nodes,
        "observed_available": True,
        "stale_after_s": snapshot_stale_after_s(),
        "detail": None,
    }


def _sizing_target(node_id: str | None) -> tuple[str | None, list[str], str | None]:
    """(node to price, every capacity-reporting node, note) for the Sizing tab.

    With several nodes and none named, the first fresh admitting node is
    priced and the note says so, instead of withholding every fit.
    """
    nodes = _capacity_node_ids()
    if node_id is not None or len(nodes) <= 1:
        return node_id, nodes, None
    return (
        nodes[0],
        nodes,
        f"showing node {nodes[0]}; {len(nodes)} nodes publish capacity — "
        f"pick a node to size another one",
    )


@router.get("/sizing")
async def serving_sizing(node_id: str | None = None) -> dict[str, Any]:
    """Per-model fit table: how many MORE instances fit right now.

    Footprint per candidate instance is ``max(measured steady-state RSS,
    predicted)`` (mmproj-aware, KV priced at the deploy default context);
    free RAM is the last published node snapshot (running deployments'
    memory is already inside "used"; loading deployments reserve only the
    part not yet in memory); the safety margin is the configurable
    ``serving_sizing_margin_fraction`` slice of total — the same margin
    enforced at deploy time.

    Degrades honestly, mirroring ``/resources``: ``observed_available:
    false`` plus a ``detail`` reason when the database is down or the
    snapshot is missing or stale — footprints still price, ``fits_now``
    stays null.
    """
    from docie_bench.serving.resources import FootprintStore
    from docie_bench.serving.sizing import compute_sizing

    target, nodes, note = _sizing_target(node_id)
    models, snapshot, placements, detail = (
        _sizing_inputs(target) if target is not None else _sizing_inputs()
    )
    report = compute_sizing(
        models,
        snapshot,
        placements,
        footprints=FootprintStore(),
        margin_fraction=get_settings().serving_sizing_margin_fraction,
    )
    payload = report.as_dict()
    payload["node"] = snapshot  # full snapshot view: capacity bar input
    payload["node_id"] = (snapshot or {}).get("node_id") or target
    payload["nodes"] = nodes
    if detail is not None or note is not None:
        payload["detail"] = detail or note
    return payload


@router.get("/activity")
async def serving_activity() -> dict[str, Any]:
    """Per-store-model request activity: a crude "how hot is this model
    right now" signal (``model_activity`` — see ``catalog.ModelActivity``).

    Purely observational today — nothing scales on this yet. It exists so
    an operator can see load next to the Sizing tab's fit numbers before
    anyone builds a decision on top of it. ``window_count`` resets whenever
    something reads-then-zeros the window (nothing does yet — a fresh
    process never sees fewer requests than actually happened, it just
    hasn't been zeroed), so treat it as "requests since window_started_at",
    not a live rate.

    Degrades honestly like ``/sizing``: an empty list plus a ``detail``
    reason when the database is down, never a 500.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    try:
        entries = ModelCatalog().list_activity()
    except CatalogUnavailableError:
        return {"entries": [], "detail": "activity unavailable: DATABASE_URL is not configured"}
    except Exception:  # noqa: BLE001 - a DB hiccup must not 500 this tile
        return {"entries": [], "detail": "activity unavailable: database error"}
    return {"entries": entries}


# Errors here are 422, NEVER 404: the Studio treats 404/501 as "endpoint not
# available" (api.ts isUnavailableStatus), so a store-removal racing the UI
# poll must surface the server's detail, not a bogus "endpoint unavailable".
@router.post("/sizing/whatif")
async def serving_sizing_whatif(request: WhatIfRequest) -> dict[str, Any]:
    """Price a hypothetical deployment mix → fits or an explicit deficit.

    Same engine, footprint math, margin and loading-placement reservation as
    ``/sizing``, so the two can never disagree. A pure computation — nothing
    deploys, nothing mutates. 422 for a model not in the store or a staged
    model that cannot be priced. With no node snapshot the plan still prices
    (``total_predicted_bytes``) but ``ok`` / ``remaining_bytes`` stay null.
    """
    from docie_bench.serving.resources import FootprintStore
    from docie_bench.serving.sizing import (
        UnknownModelError,
        UnpriceableModelError,
        compute_whatif,
    )

    target, nodes, note = _sizing_target(request.node_id)
    models, snapshot, placements, detail = (
        _sizing_inputs(target) if target is not None else _sizing_inputs()
    )
    if not models:
        # No store to resolve plan models against: the DB-down degrade path.
        raise HTTPException(
            status_code=503,
            detail=detail or "model store unavailable: cannot resolve plan models",
        )
    try:
        report = compute_whatif(
            models,
            snapshot,
            [item.model_dump() for item in request.plan],
            placements,
            footprints=FootprintStore(),
            margin_fraction=get_settings().serving_sizing_margin_fraction,
            n_parallel=request.n_parallel,
        )
    except (UnknownModelError, UnpriceableModelError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = report.as_dict()
    payload["node_id"] = (snapshot or {}).get("node_id") or target
    payload["nodes"] = nodes
    if detail is not None or note is not None:
        payload["detail"] = detail or note
    return payload


@router.get("/ports")
async def serving_ports() -> dict[str, Any]:
    """Record-derived view of the serving port window for the Deploy admin table.

    Approximate by design: like the rest of this module it reads the shared
    on-disk deployment state from the *api* netns and CANNOT socket-probe the
    worker's binds, so used/free/recommended are derived purely from the records.
    ``recommended_next`` is an explicit HINT computed by the SAME
    ``PortAllocator.recommend`` the worker uses, so the UI and the worker agree in
    logic; the worker re-derives and socket-probes authoritatively at deploy time
    and may legitimately pick a different port. Never a reservation.
    """
    from docie_bench.serving.control_plane import PortAllocator

    settings = get_settings()
    start = settings.serving_port_range_start
    end = settings.serving_port_range_end
    bind_host = settings.serving_bind_host

    records = await _control_plane().list_deployments()
    deployments: list[dict[str, Any]] = []
    used: set[int] = set()
    if isinstance(records, list):
        for record in records:
            if not isinstance(record, dict):
                continue
            spec = record.get("spec") or {}
            launch = spec.get("launch") or {}
            port = launch.get("port")
            if not isinstance(port, int):
                continue
            deployments.append(
                {
                    "name": spec.get("name"),
                    "port": port,
                    "state": record.get("state"),
                }
            )
            used.add(port)

    allocator = PortAllocator(range_start=start, range_end=end)
    try:
        recommended_next: int | None = allocator.recommend(bind_host=bind_host, reserved=used)
    except RuntimeError:
        recommended_next = None  # range exhausted -> no hint, not a 500

    free_sample = [port for port in range(start, end + 1) if port not in used][:10]

    return {
        "range": {"start": start, "end": end},
        "deployments": sorted(deployments, key=lambda item: item["port"]),
        "used": sorted(used),
        "free_sample": free_sample,
        # A hint for THIS api host's records only; a targeted deploy checks
        # its node's ports in ``by_node`` instead.
        "recommended_next": recommended_next,
        "by_node": _ports_by_node(),
    }


def _ports_by_node() -> dict[str, list[dict[str, Any]]]:
    """Live ports per owning node, from the catalog's placement endpoints.

    A stopped placement keeps no endpoint, so its reservation is invisible
    here; the owning node still re-probes at deploy time.
    """
    from urllib.parse import urlsplit

    observed = _observed_placements() or {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for name, row in observed.items():
        node_id = str(row.get("node_id") or "")
        endpoint = str(row.get("endpoint") or "")
        if not node_id or not endpoint:
            continue
        try:
            port = urlsplit(endpoint).port
        except ValueError:
            continue
        if port is None:
            continue
        grouped.setdefault(node_id, []).append(
            {"name": name, "port": port, "state": row.get("state")}
        )
    return {
        node_id: sorted(rows, key=lambda item: item["port"])
        for node_id, rows in sorted(grouped.items())
    }


@router.get("/ocr-cache")
async def ocr_cache_stats() -> dict[str, Any]:
    """OCR cache utilization: entry count, size on disk, oldest/newest entry age.

    OCRCache.get()/put() record a per-call cache_hit flag, but it was never
    aggregated or exposed anywhere -- an operator has no way to tell if the
    cache is helping, or how close it is to its ocr_cache_max_mb budget.
    Scans the shared cache directory directly (the same technique
    OCRCache.evict() already uses internally: root.glob("*.json") + stat), so
    this is accurate regardless of which api/worker replica served a given
    request -- unlike a hit/miss RATE counter, size-on-disk has no
    process-locality problem (every replica reads the same
    DOCIE_OCR_CACHE_DIR volume). A true hit-rate metric needs aggregation
    across replicas -- the same class of gap as an autoscale load signal --
    and is deliberately left for later rather than reported dishonestly here.
    """
    settings = get_settings()
    if not settings.ocr_cache_enabled:
        return {"enabled": False}

    root = Path(settings.ocr_cache_dir)
    entry_count = 0
    total_bytes = 0
    oldest_mtime: float | None = None
    newest_mtime: float | None = None
    if root.exists():
        for path in root.glob("*.json"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # evicted between glob() and stat() -- benign race
            entry_count += 1
            total_bytes += stat.st_size
            if oldest_mtime is None or stat.st_mtime < oldest_mtime:
                oldest_mtime = stat.st_mtime
            if newest_mtime is None or stat.st_mtime > newest_mtime:
                newest_mtime = stat.st_mtime

    max_bytes = settings.ocr_cache_max_mb * 1024 * 1024
    now = time.time()
    return {
        "enabled": True,
        "entry_count": entry_count,
        "total_bytes": total_bytes,
        "max_bytes": max_bytes,
        "utilization_pct": round(100 * total_bytes / max_bytes, 1) if max_bytes else None,
        "oldest_entry_age_seconds": round(now - oldest_mtime, 1) if oldest_mtime else None,
        "newest_entry_age_seconds": round(now - newest_mtime, 1) if newest_mtime else None,
    }


@router.get("/deployments/{name}")
async def deployment_status(name: str) -> Any:
    try:
        return await _control_plane().deployment_status(name)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404) from exc


@router.get("/deployments/{name}/slots")
async def deployment_slots(name: str) -> dict[str, Any]:
    """llama-server's own ``GET /slots`` introspection (#315), queried live
    and on demand for one deployment -- the same shape as
    ``code_interpreter_workers``'s live call to Judge0's own ``/workers``: a
    status card, not something baked into the reconciler's observed-state
    publish loop. 404s (the domain marker) for a deployment that is not
    llama.cpp, or one with no live endpoint yet, so the UI can render "not
    applicable" instead of a broken card.
    """
    try:
        record = await _control_plane().deployment_status(name)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        # Another node's deployment: its placement row carries the endpoint
        # and engine, and /slots is reachable over the fleet network.
        placement = _owning_placement(name)
        if placement is None:
            raise HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404) from exc
        from docie_bench.serving.reconciler import RUNTIME_BY_ENGINE

        record = {
            "spec": {"launch": {"runtime": RUNTIME_BY_ENGINE.get(str(placement.get("engine")))}},
            "endpoint": placement.get("endpoint") or None,
        }
    launch = (record.get("spec") or {}).get("launch") or {} if isinstance(record, dict) else {}
    if launch.get("runtime") != "llamacpp":
        raise HTTPException(
            status_code=404,
            detail=f"deployment {name!r} is not a llama.cpp runtime",
            headers=_DOMAIN_404,
        )
    endpoint = record.get("endpoint") if isinstance(record, dict) else None
    if not endpoint:
        raise HTTPException(
            status_code=404,
            detail=f"deployment {name!r} has no live endpoint yet",
            headers=_DOMAIN_404,
        )
    from docie_bench.serving.runtime import fetch_llamacpp_slots

    request_headers: dict[str, str] = {}
    api_key_env = launch.get("api_key_env")
    if api_key_env and (api_key := os.environ.get(api_key_env)):
        request_headers["Authorization"] = f"Bearer {api_key}"
    slots = fetch_llamacpp_slots(endpoint, headers=request_headers)
    return {"name": name, "slots": list(slots)}


def _serving_logs_dir() -> Path:
    """``<serving_home>/logs`` — the runtime stdout files the supervisor writes,
    readable by the api (it never spawned the process)."""
    return serving_home() / "logs"


@router.get("/deployments/{name}/logs")
async def deployment_logs(name: str, lines: int = 200) -> dict[str, Any]:
    """Tail a deployment's runtime log (its stdout/stderr) for the Studio.

    Reads ``<serving_home>/logs/<name>.log`` on the shared volume — the same
    file the supervisor captures ``last_error`` from — so the operator can see
    WHY a deployment failed (bad endpoint, missing binary, OOM) without shell
    access. ``last_error`` is the one-line failure summary; ``lines`` is
    the raw tail (capped). Never 500s on a missing/rotated log — an absent file
    is an empty tail, not an error.

    That last rule is why this route needed node attribution (#562). Logs are
    node-local and deliberately not aggregated, while ``last_error`` comes
    through the control plane and so resolves for a deployment on ANY node.
    A deployment owned by another machine therefore answered with its real
    error and an empty tail — indistinguishable from a rotated log, when in
    fact the logs exist and are elsewhere. ``owner_node_id`` names the machine
    that has them, and ``detail`` says so in words.

    It names the OWNER rather than "this node": ``serving_home()`` is shared
    with the api container, and resolving a node id here would mint a second
    identity for one machine (see ``serving.node_identity``), so the api only
    ever reads ownership from a placement row.
    """
    max_lines = max(1, min(int(lines), 1000))
    # Both sides come through the same helper. They used to build this path
    # independently -- this one with a containment check, the supervisor's
    # writer without -- so any name they disagreed about was a log that
    # existed and could not be read.
    logs_dir = _serving_logs_dir().resolve()
    log_path = deployment_log_path(logs_dir, name).resolve()
    if logs_dir not in log_path.parents:  # pragma: no cover - the helper guarantees it
        raise HTTPException(status_code=400, detail="invalid deployment name")

    last_error: str | None = None
    try:
        record = await _control_plane().deployment_status(name)
        if isinstance(record, dict):
            last_error = record.get("last_error") or (
                (record.get("observed") or {}).get("last_error")
                if isinstance(record.get("observed"), dict)
                else None
            )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        placement = _owning_placement(name)
        if placement is None:
            raise HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404) from exc
        last_error = placement.get("last_error")

    tail: list[str] = []
    found_locally = False
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            tail = handle.read().splitlines()[-max_lines:]
        found_locally = True
    except FileNotFoundError:
        tail = []
    except OSError as exc:  # pragma: no cover - unreadable log must not 500
        tail = [f"(log unreadable: {exc})"]
        found_locally = True
    observed = _observed_placements() or {}
    owner = str((observed.get(name) or {}).get("node_id") or "") or None
    detail: str | None = None
    if not found_locally and owner is not None:
        detail = (
            f"no log file for {name!r} on the node serving this API. It runs on "
            f"node {owner!r}, and logs are node-local — there is no central "
            f"aggregation, so read them on that machine."
        )
    return {
        "name": name,
        "last_error": last_error,
        "lines": tail,
        "owner_node_id": owner,
        "logs_found_locally": found_locally,
        "detail": detail,
    }


@router.get("/seed-progress")
async def seed_progress(channel: str) -> dict[str, Any]:
    """The latest download progress for a seed run's ``channel`` (realtime-free).

    The seed job persists its percentage to a sidecar on the shared volume; the
    Studio's polling fallback reads it here to render the same bar realtime would.
    ``progress`` is null when nothing has been written yet (or the download is
    done — the sidecar is cleared on settle)."""
    from docie_bench.serving.seed_progress import read_progress

    return {"channel": channel, "progress": read_progress(channel)}


async def trigger_deployment_load(name: str) -> tuple[str, float] | None:
    """Fire whichever event turns store model ``name`` into a live deployment,
    for a caller that hit "not live yet" and would rather wait than fail.

    Returns ``(name, eta_seconds)`` when a load/deploy was actually fired, or
    ``None`` when ``name`` is genuinely not a catalog entry at all (nothing to
    trigger — the caller's original error stands). Two cases, both real:

    * never deployed (no placement row at all) -- fires the same
      ``serving/deploy.requested`` a first :func:`scale_store_model` replica
      would, using the base name as the deployment name (the established
      convention: the first replica of ``name`` IS the bare store name). On
      a fleet, one minted replica is placed as desired state instead.
    * deployed then evicted / not yet ready (a placement row exists but none
      is live) -- fires :data:`LOAD_EVENT`, same as ``POST
      /deployments/{name}/load``.

    Best-effort on the ETA: a size-aware budget when the catalog knows the
    weights' byte size, else the same conservative floor
    :func:`_autoload_target` (the async Studio worker's own auto-reload) uses
    when it cannot stat the file directly.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.lifecycle import load_timeout_s
    from docie_bench.serving.resources import DEFAULT_DEPLOY_CONTEXT_LENGTH

    target: str | None = None
    try:
        catalog = ModelCatalog()
        entry = catalog.get(name)
        if entry is None:
            # A minted deployment name (``<model>-f09ae4``) is not a store entry;
            # its placement names the model it serves.
            placement = catalog.get_placement(name)
            model_name = str((placement or {}).get("model_name") or "")
            entry = catalog.get(model_name) if model_name else None
            if entry is None:
                return None
            target = name
            name = model_name
        placements = catalog.list_placements_for_model(name)
    except CatalogUnavailableError:
        return None

    size_bytes = entry.get("size_bytes") if isinstance(entry, dict) else None
    eta = load_timeout_s(None, size_bytes=size_bytes if isinstance(size_bytes, int) else None)

    if not placements:
        fleet_target = await asyncio.to_thread(_place_first_fleet_replica, name)
        if fleet_target is not None:
            return fleet_target, eta
        channel = f"deploy:{uuid.uuid4().hex}"
        data = {
            "model": name,
            "deployment_name": name,
            "context_length": DEFAULT_DEPLOY_CONTEXT_LENGTH,
            "channel": channel,
        }
        await send_or_503(inngest_client, inngest.Event(name=DEPLOY_EVENT, data=data))
    else:
        names = [str(row.get("name") or "") for row in placements]
        if target not in names:
            target = name if name in names else names[0]
        try:
            # remote_action: a deployment owned by another node is loaded
            # through its desired state, not an event any node may pick.
            await _fire_lifecycle_event(
                target, event=LOAD_EVENT, prefix="load", remote_action="load"
            )
        except HTTPException:
            # The deployment record vanished between the catalog read above and
            # this call (rare race) -- nothing sane left to trigger.
            return None
        return target, eta
    return name, eta


def _place_first_fleet_replica(name: str) -> str | None:
    """On a fleet, the replica a load-on-demand of ``name`` should wait for.

    An untargeted deploy event lands on whichever node Inngest picks, maybe one
    without the blob, under a name another node may also use. Instead one
    replica is placed by fit as desired state. A replica already asked for
    (desired, not yet converged) is reused, so concurrent first requests do not
    place one each; the read and the write have no ``await`` between them.
    Returns None off a fleet, where the deploy event is still right.
    """
    from docie_bench.inngest.fleet_scale import place_replicas, read_fleet_view
    from docie_bench.serving.resources import DEFAULT_DEPLOY_CONTEXT_LENGTH

    view = read_fleet_view(name)
    if view is None or not view.is_fleet:
        return None
    if view.owners:
        return sorted(view.owners)[0]
    placed = place_replicas(name, 1, view, context_length=DEFAULT_DEPLOY_CONTEXT_LENGTH)
    return str(placed[0]["name"])


def _owning_placement(name: str) -> dict[str, Any] | None:
    """The placement row for ``name``, whatever node owns it (#566).

    Best-effort and advisory: an unreadable catalog means "unknown", which
    leaves the caller's own 404 in place rather than inventing an owner.
    """
    from docie_bench.serving.catalog import ModelCatalog

    try:
        for row in ModelCatalog().list_placements():
            if str(row.get("name") or "") == name:
                return dict(row)
    except Exception:  # noqa: BLE001 - attribution must not change the status code
        return None
    return None


def _remote_lifecycle(
    name: str, placement: dict[str, Any], *, action: str
) -> dict[str, Any]:
    """Record an unload or load for a deployment this process does not own.

    Lifecycle EVENTS cannot be aimed -- they reach whichever node Inngest
    picks -- so a remote action has to go through the one channel that is
    node-scoped: desired state. An unload writes ``stopped``. A load writes
    ``running`` plus a new ``load_request`` id, which the owner carries out once
    (``plan_convergence``). Delete, pin and repair are not expressible yet
    (#590).

    The row's existing spec is PRESERVED when there is one. The spec is unused
    for a stop, but it is what a later start reads, so replacing it with a thin
    one here would quietly drop the context length and port an operator chose
    when they deployed.
    """
    from docie_bench.serving.catalog import (
        CatalogUnavailableError,
        DesiredStateConflictError,
        ModelCatalog,
    )
    from docie_bench.serving.node_liveness import stale_node_ids
    from docie_bench.serving.placement_resolver import _placement_is_live

    loading = action == "load"
    owner = str(placement.get("node_id") or "")
    try:
        catalog = ModelCatalog()
        snapshot = catalog.desired_snapshot(owner)
        snapshots = list(catalog.list_node_snapshots())
    except CatalogUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "acting on a deployment owned by another node needs the model "
                "catalog, which is not configured (DATABASE_URL)"
            ),
        ) from exc

    rows = snapshot.get("deployments")
    existing: dict[str, Any] | None = None
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and str(row.get("name") or "") == name:
            existing = row
            break

    stopped = existing is not None and str(existing.get("desired_state") or "") != "running"
    if loading and not stopped and _placement_is_live(placement):
        return {
            "event_ids": [],
            "channel": None,
            "name": name,
            "detail": f"{name!r} is already serving on node {owner!r}; nothing to change",
        }
    if not loading and stopped:
        # Already recorded as stopped. The local unload is documented as
        # idempotent, so the remote one says the same thing rather than
        # bumping a generation for no change.
        return {
            "event_ids": [],
            "channel": None,
            "name": name,
            "detail": (
                f"{name!r} is already recorded as stopped for node {owner!r}; "
                f"nothing to change"
            ),
        }

    # Preserve what the row already carries and only fill in what a start
    # would need. Replacing the dict would drop the context length and port an
    # operator chose; leaving a spec that has those but no model would leave a
    # later start with nothing to launch.
    model = str(placement.get("model_name") or name)
    existing_spec = existing.get("spec") if existing else None
    spec = dict(existing_spec) if isinstance(existing_spec, dict) else {}
    spec.setdefault("model", model)
    if loading:
        spec["load_request"] = uuid.uuid4().hex

    try:
        written = catalog.set_desired_deployment(
            owner,
            name,
            desired_state="running" if loading else "stopped",
            spec=spec,
            expected_generation=(
                int(existing["generation"]) if existing is not None else None
            ),
        )
    except DesiredStateConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"desired state for {name!r} changed under us: {exc}",
        ) from exc

    caveat = ""
    if owner in stale_node_ids(snapshots):
        # Recorded rather than refused: the intent is durable and applies when
        # the node returns. Saying nothing would let an operator read "unload
        # requested" as "unloaded".
        caveat = (
            f" Node {owner!r} has stopped reporting, so this will not take "
            f"effect until it is converging again."
        )
    return {
        "event_ids": [],
        "channel": None,
        "name": name,
        "detail": (
            f"recorded as desired state for node {owner!r} (generation "
            f"{written['node_desired_generation']}); that node's reconciler "
            f"{'loads' if loading else 'stops'} it on its next cycle.{caveat}"
        ),
    }


# How long a queued request may wait for its node before it reads as expired.
NODE_REQUEST_TTL_S = 600.0


def _require_fleet_manager(tenant: Any) -> None:
    """Node and lifecycle changes need an operator key or a Studio sign-in.

    A Studio-issued key is the client tier: it calls the serving surfaces and
    is handed to applications, so it must not drain nodes or delete deployments.
    Unauthenticated access (auth switched off) is unchanged.
    """
    legacy = not getattr(tenant, "authenticated", False) or (
        getattr(tenant, "operator", False) or getattr(tenant, "studio_user", False)
    )
    if not authz.decide(tenant, "fleet:write", legacy=legacy):
        raise HTTPException(
            status_code=403,
            detail=(
                "changing serving nodes or deployments needs an operator key "
                "or a Studio sign-in"
            ),
        )


def _route_to_owner(
    name: str,
    *,
    event: str,
    extra: dict[str, Any] | None,
    remote_action: str | None,
) -> dict[str, Any] | None:
    """Send a lifecycle action to the node that owns ``name`` (#590).

    ``None`` leaves the caller on the event path: a single node (every event
    lands on it), no catalog, or no known owner. Otherwise a load or unload
    of a deployment desired state manages goes through desired state, as
    before; every other action is queued as a request the owner runs on its
    next cycle. A delete also removes the desired row, so convergence
    cannot start the deployment again.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.node_liveness import stale_node_ids

    placement = _owning_placement(name)
    owner = str((placement or {}).get("node_id") or "")
    if not owner:
        return None
    try:
        catalog = ModelCatalog()
        snapshots = list(catalog.list_node_snapshots())
    except CatalogUnavailableError:
        return None
    stale = stale_node_ids(snapshots)
    reporting = [s for s in snapshots if str(s.get("node_id") or "") not in stale]
    if len(reporting) < 2:
        return None
    if owner in stale:
        raise HTTPException(
            status_code=409,
            detail=(
                f"deployment {name!r} runs on serving node {owner!r}, which has "
                f"stopped reporting; a request queued for it would not run"
            ),
        )
    verb = {
        DELETE_EVENT: "delete",
        LOAD_EVENT: "load",
        UNLOAD_EVENT: "unload",
        REPAIR_EVENT: "repair",
        RECONFIGURE_EVENT: "reconfigure",
        PIN_EVENT: "pin" if (extra or {}).get("pinned", True) else "unpin",
    }.get(event)
    if verb is None:
        return None
    desired_rows = catalog.desired_snapshot(owner).get("deployments") or []
    desired = next(
        (row for row in desired_rows if isinstance(row, dict) and row.get("name") == name),
        None,
    )
    if desired is not None and remote_action and verb in ("load", "unload"):
        return _remote_lifecycle(name, placement or {}, action=remote_action)
    if desired is not None and verb == "delete":
        catalog.delete_desired_deployment(
            owner, name, expected_generation=int(desired.get("generation") or 0)
        )
    args = {k: v for k, v in (extra or {}).items() if k != "pinned"}
    request = catalog.enqueue_node_request(owner, name, verb, args)
    return {
        "event_ids": [],
        "channel": None,
        "name": name,
        "node_id": owner,
        "request_id": request["id"],
        "detail": f"{verb} queued for serving node {owner!r}; it runs on that node's next cycle",
    }


async def _fire_lifecycle_event(
    name: str,
    *,
    event: str,
    prefix: str,
    extra: dict[str, Any] | None = None,
    remote_action: str | None = None,
) -> dict[str, Any]:
    """404-gate ``name`` then fire one ``serving/*`` lifecycle event.

    On a fleet the event is not used: it would reach whichever node Inngest
    picks. The action goes to the owning node as a request instead
    (:func:`_route_to_owner`), for this node's own deployments too.

    Shared shape for delete/load/unload/pin: the api can neither spawn nor
    kill a runtime (different PID namespace, and only the serving service may
    write ``deployments.json``), so every mutation is an event handled on the
    single-replica ``serving`` service. Returns the event id(s) + channel to
    poll; 404 for an unknown deployment so a typo never queues a no-op job.
    """
    routed = _route_to_owner(name, event=event, extra=extra, remote_action=remote_action)
    if routed is not None:
        return routed
    try:
        await _control_plane().deployment_status(name)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        # Not on THIS node's disk. It may still exist, on another node (#562):
        # these handlers read the local deployments.json, so a perfectly live
        # remote deployment reaches here. A 404 would tell the operator it does
        # not exist, which is both wrong and the kind of wrong that sends them
        # looking in the right place last.
        placement = _owning_placement(name)
        owner = str(placement.get("node_id") or "") if placement else ""
        if placement is not None and owner and remote_action:
            # Expressible as desired state, which IS node-scoped.
            return _remote_lifecycle(name, placement, action=remote_action)
        if owner:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"deployment {name!r} runs on serving node {owner!r}, and "
                    f"lifecycle events are delivered to whichever node Inngest "
                    f"picks -- so this cannot act on it. Load and unload work "
                    f"remotely (they are expressible as desired state); delete, "
                    f"pin and repair are not yet (#590). Run it on that node "
                    f"(`docie-serving stop {name}`)"
                ),
                headers=_DOMAIN_404,
            ) from exc
        raise HTTPException(status_code=404, detail=str(exc), headers=_DOMAIN_404) from exc
    channel = f"{prefix}:{uuid.uuid4().hex}"
    data: dict[str, Any] = {"name": name, "channel": channel, **(extra or {})}
    ids = await send_or_503(inngest_client, inngest.Event(name=event, data=data))
    return {"event_ids": list(ids), "channel": channel, "name": name}


@router.delete("/deployments/{name}")
async def delete_deployment(name: str, tenant: TenantDependency) -> dict[str, Any]:
    """Delete a deployment: stop its process, free its port, remove the record.

    Handled on the serving service (the only process that can stop the
    runtime); also removes the deployment's observed placement row.
    """
    _require_fleet_manager(tenant)
    return await _fire_lifecycle_event(name, event=DELETE_EVENT, prefix="delete")


@router.post("/deployments/{name}/load")
async def load_deployment(name: str, tenant: TenantDependency) -> dict[str, Any]:
    """Load (start) a deployment: fire ``serving/load.requested``.

    Idempotent — loading an already-running deployment is a no-op. May
    unload least-recently-used unpinned deployments when that makes the
    load fit. Also starts manually stopped deployments.

    A deployment owned by another node gets a durable load request instead of
    an event, and the response carries no channel.
    """
    _require_fleet_manager(tenant)
    return await _fire_lifecycle_event(
        name, event=LOAD_EVENT, prefix="load", remote_action="load"
    )


@router.post("/deployments/{name}/unload")
async def unload_deployment(name: str, tenant: TenantDependency) -> dict[str, Any]:
    """Unload a deployment, keeping its configuration.

    Unlike delete, the record, its port reservation and its placement row
    all survive — the deployment is marked ``phase=evicted`` /
    ``activation=managed``, and the next request to it reloads it
    automatically instead of failing.

    Works on a deployment owned by ANOTHER node (#536): an unload is
    expressible as desired state, which is the one channel that can be aimed at
    a node, so this records it for the owner instead of answering 409. The
    response then carries no channel -- the owning node converges on its own
    cycle, so there is no progress stream to follow.
    """
    _require_fleet_manager(tenant)
    return await _fire_lifecycle_event(
        name, event=UNLOAD_EVENT, prefix="unload", remote_action="unload"
    )


async def existing_deployment_records() -> list[dict[str, Any]]:
    """Every deployment record in the shared on-disk state (replica math input
    for the scale endpoint and the replicated-deploy trigger).

    The records, not just their names: replica membership is decided by the
    launch alias (``control_plane.replica_group_of``), which a name alone does
    not carry.
    """
    records = await _control_plane().list_deployments()
    return [
        record
        for record in (records if isinstance(records, list) else [])
        if isinstance(record, dict) and (record.get("spec") or {}).get("name")
    ]


def _gib(value: int) -> str:
    return f"{value / (1024 ** 3):.1f} GiB"


def admit_replica_ram(
    model: str,
    added_instances: int,
    context_length: int | None,
    n_parallel: int = 1,
    node_id: str | None = None,
) -> None:
    """RAM admission gate for launching ``added_instances`` MORE instances of
    ``model``: N x the per-instance footprint must fit the sizing budget.

    ``node_id`` prices the node a targeted deploy will land on. Without it and
    with several nodes, the gate refuses only when every eligible node is
    priced and together they cannot take ``added_instances``.

    Prices with the SAME engine as ``/sizing/whatif`` (``compute_whatif`` —
    footprint formula, safety margin, loading-placement reservation, and now
    also ``n_parallel``), so this gate and the Sizing tab can never disagree.
    Raises a 422 with the explicit deficit when the plan PROVABLY does not fit.

    Fail-open by design when nothing can be proven: no catalog / no (or stale)
    node snapshot / an unpriceable model all admit the deploy — the serving
    container's live per-instance fit gate (``lifecycle.assess_fit``) remains
    the runtime backstop, and refusing on ignorance would turn every degraded
    observability state into a deploy outage.
    """
    if added_instances < 1:
        return
    from docie_bench.serving.resources import FootprintStore
    from docie_bench.serving.sizing import (
        UnknownModelError,
        UnpriceableModelError,
        compute_whatif,
    )

    models, snapshot, placements, _detail = (
        _sizing_inputs(node_id) if node_id is not None else _sizing_inputs()
    )
    if node_id is None and models and snapshot is None:
        _admit_across_fleet(model, added_instances, context_length, n_parallel)
        return
    if not models or snapshot is None:
        return
    try:
        report = compute_whatif(
            models,
            snapshot,
            [
                {
                    "model": model,
                    "instances": added_instances,
                    "context_length": context_length,
                }
            ],
            placements,
            footprints=FootprintStore(),
            margin_fraction=get_settings().serving_sizing_margin_fraction,
            n_parallel=n_parallel,
        )
    except (UnknownModelError, UnpriceableModelError):
        return
    if report.ok is False:
        item = report.per_item[0]
        free = report.free_effective_bytes or 0
        where = f" on node {node_id!r}" if node_id is not None else ""
        raise HTTPException(
            status_code=422,
            detail=(
                f"not enough RAM{where} to launch {added_instances} more instance(s) of "
                f"{model!r}: {added_instances} x {_gib(item.footprint_bytes)} per "
                f"instance = {_gib(report.total_predicted_bytes)} needed, but only "
                f"{_gib(max(free, 0))} is available after the safety margin and "
                f"loading reservations (short by {_gib(report.deficit_bytes or 0)}). "
                f"Lower the replica count, or free RAM by unloading/deleting a "
                f"deployment (see the Sizing tab)."
            ),
        )


def _admit_across_fleet(
    model: str, added_instances: int, context_length: int | None, n_parallel: int
) -> None:
    """Untargeted admission with several nodes: refuse only a provable deficit.

    An untargeted deploy lands on whichever node Inngest picks, so no single
    node's budget decides it; the fleet's summed ``fits_now`` over eligible,
    fully priced nodes does. Anything unknowable admits.
    """
    from docie_bench.serving.catalog import ModelCatalog
    from docie_bench.serving.node_liveness import stale_node_ids
    from docie_bench.serving.node_selection import rank_nodes

    try:
        catalog = ModelCatalog()
        models = catalog.list()
        snapshots = _capacity_reporting(catalog.list_node_snapshots())
        placements = list(catalog.list_placements())
    except Exception:  # noqa: BLE001 - fail open, like the single-node gate
        return
    if len(snapshots) < 2:
        return
    candidates = rank_nodes(
        model,
        models=models,
        snapshots=snapshots,
        placements=placements,
        stale=stale_node_ids(snapshots),
        context_length=context_length,
        n_parallel=n_parallel,
        margin_fraction=get_settings().serving_sizing_margin_fraction,
    )
    eligible = [c for c in candidates if c.eligible or c.fits_now == 0]
    if not eligible or any(c.fits_now is None for c in eligible):
        return
    room = sum(c.fits_now or 0 for c in eligible)
    if room >= added_instances:
        return
    per_node = "; ".join(f"{c.node_id}: {c.fits_now}" for c in eligible)
    raise HTTPException(
        status_code=422,
        detail=(
            f"not enough RAM in the fleet to launch {added_instances} more "
            f"instance(s) of {model!r}: the admitting nodes fit {room} in total "
            f"({per_node}). Lower the replica count, free RAM on a node, or add one."
        ),
    )


class ScaleRequest(BaseModel):
    """Body of POST /store/{name}/scale — the TARGET total replica count."""

    replicas: int = Field(ge=1, le=16)
    context_length: int | None = None
    # llama-server request slots (#248/#321): 32 is an operator sanity ceiling,
    # not a llama.cpp hard limit.
    n_parallel: int = Field(default=1, ge=1, le=32)
    cache_reuse: int | None = Field(default=None, ge=1)
    chat_template_file: str | None = None
    batch_size: int | None = Field(default=None, ge=1)
    ubatch_size: int | None = Field(default=None, ge=1)
    numa: str | None = None
    cpu_threads: int | None = Field(default=None, ge=1)
    cpu_threads_batch: int | None = Field(default=None, ge=1)
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    reasoning_budget: int | None = Field(default=None, ge=-1)
    reasoning_budget_message: str | None = None
    flash_attn: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)


@router.post("/store/{name}/scale")
async def scale_store_model(
    name: str, request: ScaleRequest, tenant: TenantDependency
) -> dict[str, Any]:
    """Scale a store model to ``replicas`` total addressable deployments.

    Deploying the SAME store model several times means several records — the
    first is the bare store name, the rest are ``<name>-2``/``-3``/… on their
    own auto-allocated ports (control_plane.replica_names_to_add). Idempotent:
    already at the target, nothing happens.

    Scale UP first passes the RAM admission gate (``admit_replica_ram`` — N x
    per-instance footprint against the live sizing budget; a provable deficit
    is a 422, an unknowable budget admits and leaves the serving container's
    fit gate as the backstop), then fans out one ordinary
    ``serving/deploy.requested`` per new replica (each carrying
    ``deployment_name``), so every deploy reuses the proven single-deploy job —
    timeouts, port reallocation, placement recording — with no long-running
    scale job.

    Scale DOWN fans out one ``serving/delete.requested`` per surplus replica —
    highest suffix first, the bare base record always survives — reusing the
    real teardown job (kill process, free port, DELETE placement row), so a
    drained replica leaves the load-balancing rotation exactly like a deleted
    deployment.

    Counts span the fleet (placements + desired state). With more than one
    node reporting, new replicas are placed by fit as desired state on
    distinct nodes and surplus ones removed through their owner's desired
    state, so the response carries no channel (#664 A4).
    """
    _require_fleet_manager(tenant)
    from docie_bench.inngest.fleet_scale import (
        merged_records,
        place_replicas,
        read_fleet_view,
        remove_replicas,
    )
    from docie_bench.serving.control_plane import (
        count_replica_deployments,
        replica_names_to_add,
        replica_names_to_remove,
    )
    from docie_bench.serving.resources import DEFAULT_DEPLOY_CONTEXT_LENGTH

    view = read_fleet_view(name)
    existing = merged_records(name, await existing_deployment_records(), view)
    to_add = replica_names_to_add(name, existing, request.replicas)
    to_remove = replica_names_to_remove(name, existing, request.replicas)
    current = count_replica_deployments(name, existing)
    if view is not None and view.is_fleet and (to_add or to_remove):
        placed = (
            await asyncio.to_thread(
                place_replicas,
                name,
                len(to_add),
                view,
                context_length=request.context_length or DEFAULT_DEPLOY_CONTEXT_LENGTH,
                n_parallel=request.n_parallel,
            )
            if to_add
            else []
        )
        removed = remove_replicas(name, len(to_remove), view) if to_remove else []
        return {
            "model": name,
            "target": request.replicas,
            "current": current,
            "adding": [row["name"] for row in placed],
            "removing": [row["name"] for row in removed],
            "placed": placed + removed,
            "event_ids": [],
            "channel": None,
        }
    if to_add:
        admit_replica_ram(
            name, len(to_add), request.context_length, n_parallel=request.n_parallel
        )
        ctx_len = request.context_length or DEFAULT_DEPLOY_CONTEXT_LENGTH
        channel = f"scale:{uuid.uuid4().hex}"
        event_ids: list[str] = []
        for deployment_name in to_add:
            data: dict[str, Any] = {
                "model": name,
                "deployment_name": deployment_name,
                "context_length": ctx_len,
                "channel": channel,
            }
            if request.n_parallel > 1:
                data["n_parallel"] = request.n_parallel
            if request.cache_reuse is not None:
                data["cache_reuse"] = request.cache_reuse
            if request.chat_template_file is not None:
                data["chat_template_file"] = request.chat_template_file
            if request.batch_size is not None:
                data["batch_size"] = request.batch_size
            if request.ubatch_size is not None:
                data["ubatch_size"] = request.ubatch_size
            if request.numa is not None:
                data["numa"] = request.numa
            if request.cpu_threads is not None:
                data["cpu_threads"] = request.cpu_threads
            if request.cpu_threads_batch is not None:
                data["cpu_threads_batch"] = request.cpu_threads_batch
            if request.cache_type_k is not None:
                data["cache_type_k"] = request.cache_type_k
            if request.cache_type_v is not None:
                data["cache_type_v"] = request.cache_type_v
            if request.reasoning_budget is not None:
                data["reasoning_budget"] = request.reasoning_budget
            if request.reasoning_budget_message is not None:
                data["reasoning_budget_message"] = request.reasoning_budget_message
            if request.flash_attn is not None:
                data["flash_attn"] = request.flash_attn
            if request.timeout_seconds is not None:
                data["timeout_seconds"] = request.timeout_seconds
            ids = await send_or_503(inngest_client, inngest.Event(name=DEPLOY_EVENT, data=data))
            event_ids.extend(ids)
        return {
            "model": name,
            "target": request.replicas,
            "current": current,
            "adding": to_add,
            "removing": [],
            "event_ids": event_ids,
            "channel": channel,
        }
    if to_remove:
        channel = f"scale:{uuid.uuid4().hex}"
        event_ids = []
        for deployment_name in to_remove:
            ids = await send_or_503(
                inngest_client,
                inngest.Event(
                    name=DELETE_EVENT,
                    data={"name": deployment_name, "channel": channel},
                ),
            )
            event_ids.extend(ids)
        return {
            "model": name,
            "target": request.replicas,
            "current": current,
            "adding": [],
            "removing": to_remove,
            "event_ids": event_ids,
            "channel": channel,
        }
    return {
        "model": name,
        "target": request.replicas,
        "current": current,
        "adding": [],
        "removing": [],
        "event_ids": [],
        "channel": None,
    }


class RepairRequest(BaseModel):
    """Body of POST /deployments/{name}/repair.

    ``port=None`` (default) auto-reallocates a free port; an explicit port is
    honored verbatim. Recovery without delete+recreate.
    """

    port: int | None = None


@router.post("/deployments/{name}/repair")
async def repair_deployment(
    name: str, request: RepairRequest, tenant: TenantDependency
) -> dict[str, Any]:
    """Recover a stuck or failed deployment in place.

    Redeploys the same launch configuration on a (re)allocated port and
    resets the restart counter — recovery for a deployment stuck failing to
    bind its port (for example when another process still holds it), without
    losing the deployment's config. ``port=None`` picks a free port
    automatically; an explicit port is honored.
    """
    _require_fleet_manager(tenant)
    extra = {"port": request.port} if request.port is not None else None
    return await _fire_lifecycle_event(name, event=REPAIR_EVENT, prefix="repair", extra=extra)


class ReconfigureRequest(BaseModel):
    """Editable defaults for an existing deployment.

    The context window is a runtime allocation and therefore requires a
    process restart when the deployment is hot. ``max_tokens=None`` clears a
    deployment-specific output cap and restores the model-family default.
    """

    context_length: int = Field(ge=128, le=1_048_576)
    max_tokens: int | None = Field(default=None, ge=1, le=131_072)


@router.patch("/deployments/{name}")
async def reconfigure_deployment(
    name: str, request: ReconfigureRequest, tenant: TenantDependency
) -> dict[str, Any]:
    """Edit a deployment in place and restart it when currently running."""
    _require_fleet_manager(tenant)
    return await _fire_lifecycle_event(
        name,
        event=RECONFIGURE_EVENT,
        prefix="reconfigure",
        extra={
            "context_length": request.context_length,
            "max_tokens": request.max_tokens,
        },
    )


class PinRequest(BaseModel):
    """Body of POST /deployments/{name}/pin."""

    pinned: bool = True


@router.post("/deployments/{name}/pin")
async def pin_deployment(
    name: str, request: PinRequest, tenant: TenantDependency
) -> dict[str, Any]:
    # An event (not an in-place write) because ``pinned`` lives in
    # deployments.json and only the serving service writes that file.
    """Pin or unpin a deployment — pinned deployments are never auto-unloaded."""
    _require_fleet_manager(tenant)
    return await _fire_lifecycle_event(
        name, event=PIN_EVENT, prefix="pin", extra={"pinned": request.pinned}
    )


def _ondisk_store_view() -> list[dict[str, Any]]:
    """The seeded store read from the ON-DISK index — the authoritative list of
    what is actually deployable (``serve_store_model`` reads the same index).

    Independent of the Postgres catalog, so a model seeded without DATABASE_URL
    (or during a catalog hiccup) still shows in Models instead of silently
    vanishing — the store/catalog desync this closes. Size is measured from
    disk (a file's size, or a snapshot directory's tree sum).
    """
    from docie_bench.serving.catalog import available_backends
    from docie_bench.serving.model_store import FAMILIES, ModelStore

    store = ModelStore(model_store_root())
    view: list[dict[str, Any]] = []
    for entry in store.list():
        contract = FAMILIES.get(entry.family)
        path = entry.model_path
        try:
            if path.is_dir():
                size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            else:
                size = path.stat().st_size
        except OSError:
            size = None
        view.append(
            {
                "name": entry.name,
                "family": entry.family,
                "vision": bool(contract and contract.vision),
                "embedding": bool(contract and contract.embedding),
                "reranker": bool(contract and contract.reranker),
                "transcription": bool(contract and contract.transcription),
                "speech": bool(contract and contract.speech),
                "decision": bool(contract and contract.decision),
                "analyzer": bool(contract and contract.analyzer),
                "trust_remote_code": bool(contract and contract.trust_remote_code),
                "structured_extraction": bool(contract and contract.structured_extraction),
                "available_backends": available_backends(entry.family),
                "has_mmproj": entry.mmproj_path is not None,
                "source": entry.source,
                "size_bytes": size,
                "placement": None,
                "created_at": None,
                "updated_at": None,
            }
        )
    return view


@router.get("/store")
async def list_store() -> Any:
    """The local model store the Studio reads — GGUFs AND encoder snapshots.

    Sourced from the ON-DISK store index (authoritative: exactly what
    ``serve_store_model`` can deploy), then enriched with the Postgres catalog's
    placement/timestamps when a catalog is configured. Reading on-disk first
    means a model seeded without DATABASE_URL still appears — no store/catalog
    desync. ``model_path``/``mmproj_path`` (container filesystem paths) are
    internal sizing inputs and are never included in the response.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

    entries = _ondisk_store_view()
    # Best-effort catalog enrichment (placement + timestamps); never fatal.
    try:
        catalog = {row["name"]: row for row in ModelCatalog().list()}
    except CatalogUnavailableError:
        catalog = {}
    except Exception:  # noqa: BLE001 - catalog hiccup must not blank the store list
        logger.warning("store catalog enrichment failed; serving on-disk view", exc_info=True)
        catalog = {}
    # Models the catalog knows but THIS node has no blob for -- i.e. seeded on
    # another node (#562). Without them the Studio shows one node's disk as the
    # fleet's store, and a deploy of a model it cannot see simply fails.
    known = {entry["name"] for entry in entries}
    for name, row in sorted(catalog.items()):
        if name in known:
            continue
        entries.append(_store_entry_from_catalog(name, row))
    node_stores = _store_models_by_node()
    for entry in entries:
        extra = catalog.get(entry["name"])
        if extra:
            entry["placement"] = extra.get("placement")
            entry["created_at"] = extra.get("created_at")
            entry["updated_at"] = extra.get("updated_at")
        entry["nodes"] = _presence_across_nodes(str(entry["name"]), node_stores)
        entry.pop("model_path", None)
        entry.pop("mmproj_path", None)
    return entries


def _store_models_by_node() -> dict[str, list[str] | None]:
    """What each node reports holding, ``None`` for a node that has not said.

    Best-effort: an unreadable node table yields nothing, so the store listing
    degrades to un-annotated rather than failing.
    """
    from docie_bench.serving.catalog import ModelCatalog

    try:
        snapshots = ModelCatalog().list_node_snapshots()
    except Exception:  # noqa: BLE001 - annotation must not blank the store list
        return {}
    return {
        str(row.get("node_id") or ""): row.get("store_models")
        for row in snapshots
        if row.get("node_id")
    }


def _presence_across_nodes(
    name: str, node_stores: dict[str, list[str] | None]
) -> dict[str, list[str]]:
    """Which nodes hold ``name``, which do not, and which have not reported.

    The distinction matters for what an operator does next: `missing` means
    re-seed that node, `unreported` means wait for its next publish (or check
    whether it is reporting at all). Collapsing them into one list would turn
    "we do not know" into "it is not there".
    """
    present: list[str] = []
    missing: list[str] = []
    unreported: list[str] = []
    for node_id, models in sorted(node_stores.items()):
        if models is None:
            unreported.append(node_id)
        elif name in models:
            present.append(node_id)
        else:
            missing.append(node_id)
    return {"present": present, "missing": missing, "unreported": unreported}


def _store_entry_from_catalog(name: str, row: dict[str, Any]) -> dict[str, Any]:
    """A store row for a model seeded on another node (#562).

    Deliberately thin: size and mmproj presence are properties of a blob this
    process cannot see. What it can say is that the model exists, what family
    it is, and -- via the `nodes` annotation added by the caller -- where its
    blob actually is.
    """
    from docie_bench.serving.catalog import available_backends
    from docie_bench.serving.model_store import FAMILIES

    family = str(row.get("family") or "")
    contract = FAMILIES.get(family)
    return {
        "name": name,
        "family": family,
        "vision": bool(contract and contract.vision),
        "embedding": bool(contract and contract.embedding),
        "reranker": bool(contract and contract.reranker),
        "transcription": bool(contract and contract.transcription),
        "speech": bool(contract and contract.speech),
        "decision": bool(contract and contract.decision),
        "analyzer": bool(contract and contract.analyzer),
        "trust_remote_code": bool(contract and contract.trust_remote_code),
        "structured_extraction": bool(contract and contract.structured_extraction),
        "available_backends": available_backends(family),
        "has_mmproj": None,
        "source": row.get("source"),
        "size_bytes": row.get("size_bytes"),
        "placement": None,
        "created_at": None,
        "updated_at": None,
        # This process has no blob for it, so nothing here was read from disk.
        "store_view": "catalog",
    }


@router.get("/families")
async def list_families() -> Any:
    """Known model families and how each must be served."""
    from docie_bench.serving.model_store import FAMILIES

    return [
        {
            "name": fam.name,
            "vision": fam.vision,
            "needs_mmproj": fam.needs_mmproj,
            "tools": fam.tools,
            "embedding": fam.embedding,
            "reranker": fam.reranker,
            "transcription": fam.transcription,
            "speech": fam.speech,
            "decision": fam.decision,
            "multi_vector": fam.multi_vector,
            "dense_embedding": fam.dense_embedding,
            "analyzer": fam.analyzer,
            "structured_extraction": fam.structured_extraction,
            "encoder_backend": fam.encoder_backend,
            "transformers_runtime": fam.transformers_runtime,
            "trust_remote_code": fam.trust_remote_code,
            "ollama_faithful": fam.ollama_faithful,
            "template_delivery": str(fam.template_delivery),
        }
        for fam in FAMILIES.values()
    ]


@router.get("/benchmarks")
async def list_benchmarks() -> list[dict[str, Any]]:
    """List completed benchmark runs (no ControlPlane method — read runs_dir)."""
    runs_dir = get_settings().runs_dir
    results: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return results
    for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir():
            continue
        record: dict[str, Any] = {"run": entry.name, "path": str(entry)}
        metrics_path = entry / "metrics.json"
        if metrics_path.exists():
            try:
                record["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record["metrics"] = None
        results.append(record)
    return results


__all__ = ["router"]
