"""Resolve a ``store:<name>`` model reference to a ready-to-use ModelProfile.

This is the single seam that connects a *deployment* (a ``ModelPlacement`` row
written by the deploy job) to an *extraction* (a ``ModelProfile`` the LLM
client consumes). Both ``docie_bench.api.resolve_profile`` and
``docie_bench.inngest.functions._resolve_profile`` delegate ``store:`` refs
here, so deploying a store model is all it takes to extract with it — no
models.yaml edit, no env change.

Style precedence (the load-bearing rule):

1. ``placement.negotiated_style`` — the probed known-good style, once the
   probe-at-deploy pass fills it in.
2. The family's declared ``response_format_style`` when the family delivers
   its template out-of-band (``nuextract3``'s ``chat_template_kwargs``,
   ``nuextract_v1``'s in-prompt format). Substituting an engine default here
   would silently break the family contract — e.g. emitting
   ``openai_json_schema`` for a nuextract3 placement disables vision
   extraction.
3. ``ENGINE_DEFAULT_STYLE[engine]`` for generic OpenAI-chat families.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from typing import Any

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
from docie_bench.serving.model_store import FAMILIES, FamilyContract, TemplateDelivery
from docie_bench.serving.node_liveness import stale_node_ids
from docie_bench.settings import get_settings

logger = logging.getLogger(__name__)

STORE_PROFILE_PREFIX = "store:"

# Per-engine default response-format style for GENERIC families only (see the
# module docstring for the full precedence rule).
ENGINE_DEFAULT_STYLE: dict[str, str] = {
    # Strongest style llama.cpp supports; the client's negotiation ladder
    # downgrades from there if the grammar fails to compile.
    "llama-server": "openai_json_schema",
    # Ollama's json_schema path returns empty content on several models, so
    # json_object is the safe universal default (see llm.model_catalog).
    "ollama": "json_object",
    # The transformers shim free-generates (it ignores response_format), so it
    # cannot enforce a grammar — rely on the prompt for JSON, never advertise a
    # constraint the server drops. (Last-resort path; best-effort extraction.)
    "transformers": "none",
}

_FALLBACK_STYLE = "openai_json_schema"


class PlacementError(RuntimeError):
    """A ``store:<name>`` reference could not be resolved to a live deployment."""


class PlacementNotFoundError(PlacementError):
    """No catalog entry or no live placement for the referenced store model."""


class PlacementNotReadyError(PlacementError):
    """A placement exists but its deployment is not serving yet."""


def runtime_of_engine(engine: object) -> str | None:
    """``ModelProfile.runtime`` for a placement row's engine label."""
    label = str(engine or "").strip()
    if not label:
        return None
    return "llamacpp" if label == "llama-server" else label


def _resolve_style(
    placement: dict[str, object], contract: FamilyContract | None, engine: str
) -> str:
    negotiated = placement.get("negotiated_style")
    if negotiated:
        return str(negotiated)
    if contract is not None and contract.template_delivery != TemplateDelivery.OPENAI_JSON_SCHEMA:
        # Purpose-built family: its template is delivered out-of-band, so its
        # declared style is binding — never swap in an engine default.
        return contract.response_format_style
    return ENGINE_DEFAULT_STYLE.get(engine, _FALLBACK_STYLE)


def endpoint_is_loopback(url: str) -> bool:
    """True when ``url``'s host is only reachable from its own machine.

    The deploy runtime records its endpoint from the WORKER's point of view, so
    a loopback (127.0.0.0/8, ``localhost``, ``::1``) or unspecified (0.0.0.0)
    host is worker-local: in the split api/worker compose topology no other
    container can ever reach it. Callers that run in a different process/host
    than the deploy runtime should reject such endpoints up front instead of
    burning the client's timeout on doomed connect retries.
    """
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _placement_is_live(placement: dict[str, Any]) -> bool:
    # PR-1 contract: a non-live row stores endpoint "" (the column is NOT NULL),
    # and EVERY reader must treat "" as "no live endpoint" — never route into it,
    # whatever the state column momentarily says.
    return (
        str(placement.get("state") or "") == "ready"
        and bool(str(placement.get("endpoint") or "").strip())
    )


# Round-robin state for replica routing: one counter per store model, guarded
# by a lock because resolution runs on concurrent request threads. See
# round_robin_choice for the consistency model.
_ROUND_ROBIN_LOCK = threading.Lock()
_ROUND_ROBIN_COUNTERS: dict[str, int] = {}


def round_robin_choice(
    model_name: str, candidates: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Pick the next live replica of ``model_name`` in rotation.

    Candidates are ordered by record name (``base`` < ``base-2`` < …) so the
    rotation sequence is deterministic, then indexed by a per-model counter.

    CONSISTENCY MODEL (stated honestly): the counter is process-local and
    in-memory. Each api/worker process rotates independently, a restart resets
    the counter to zero, and nothing is coordinated across processes — the
    guarantee is per-process rotation (successive calls in one process never
    hit the same replica twice while several are live), which composes into
    approximately uniform distribution across processes. When the live set
    changes size between calls (a replica died or scaled in/out), the modulo
    re-maps the counter and one endpoint may be skipped or repeated once —
    acceptable for load balancing, but this function alone has no session
    affinity (successive calls for the same conversation can land on
    different replicas). Requests carrying a session id go through
    :func:`session_affinity_choice` instead, which derives its pick by
    hashing rather than rotating, so it needs none of this state.
    """
    ordered = sorted(candidates, key=lambda p: str(p.get("name") or ""))
    with _ROUND_ROBIN_LOCK:
        index = _ROUND_ROBIN_COUNTERS.get(model_name, 0)
        _ROUND_ROBIN_COUNTERS[model_name] = index + 1
    return ordered[index % len(ordered)]


def _affinity_weight(session_id: str, model_name: str, replica_name: str) -> int:
    """Rendezvous weight of one replica for one session.

    ``hashlib`` rather than the builtin ``hash``: str hashing is salted per
    process (``PYTHONHASHSEED``), so ``hash`` would hand two api processes
    different answers for the same session — the exact failure this function
    exists to remove.
    """
    digest = hashlib.blake2b(
        f"{model_name}\x00{session_id}\x00{replica_name}".encode(),
        digest_size=16,
    ).digest()
    return int.from_bytes(digest, "big")


def session_affinity_choice(
    session_id: str, model_name: str, candidates: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Pick a replica of ``model_name`` for ``session_id``, so later turns of
    the same conversation reach the same replica.

    Each top-level ``/v1/chat/completions`` call is independently
    round-robined by default, which can bounce a multi-turn conversation
    across replicas turn to turn and defeat llama-server's prefix-KV cache.
    Reusing the ``session_id`` already threaded through the Playground for
    docs-search continuity gives this a free, request-visible affinity key.

    CHOSEN BY HASHING, NOT REMEMBERED. Highest-random-weight (rendezvous)
    selection: weigh every live replica against the session key and take the
    maximum. The assignment is therefore a pure function of the session id and
    the live set, which is what makes it hold where a remembered pin could not
    — extraction resolves placements on the ``worker`` service, which is built
    to scale (``--scale worker=3``), so a process-local pin map gave a
    session's second turn only a 1-in-N chance of reaching the process holding
    its pin. Nothing is stored, so there is also nothing to coordinate between
    processes, nothing to lose on restart, and no per-session entry to grow.

    Removing a replica only reassigns the sessions that were on it: the
    surviving replicas keep their weights, so the maximum among them is
    unchanged for every other session. That is the property a modulo over the
    candidate count would not have.

    Honest limits:
    - Assignment is hash-uniform, not perfectly even. Over few sessions the
      split can be lumpy (two sessions may weigh the same replica highest);
      it evens out with volume. Requests WITHOUT a session id still go through
      :func:`round_robin_choice`, so plain load balancing is unaffected.
    - ``resolve_store_profile``'s single-live-replica shortcut bypasses this
      function entirely, which is correct routing either way.
    - A session follows its replica's identity, not its node, so a deployment
      that moves node keeps its sessions.
    """
    return max(
        candidates,
        key=lambda candidate: (
            _affinity_weight(session_id, model_name, str(candidate.get("name") or "")),
            # Total order even in the (astronomically unlikely) weight tie, so
            # every process breaks it the same way.
            str(candidate.get("name") or ""),
        ),
    )


def _record_activity_best_effort(name: str, catalog: ModelCatalog) -> None:
    """Bump ``model_activity`` for ``name`` — best-effort, mirroring
    ``profile_resolver._catalog_family``'s swallow pattern for a similar
    advisory lookup. An activity-tracking hiccup (a DB error, or a rare
    concurrent-insert race on the model's very first request) must never
    break resolution for a request that otherwise resolved cleanly.
    """
    try:
        catalog.record_activity(name)
    except Exception:  # noqa: BLE001 - see docstring
        logger.debug("model-activity bump failed for %r", name, exc_info=True)


# Last-known-good catalog reads, so an unreachable catalog does not make a
# running model unroutable (#532). Keyed by store model name; holds the store
# entry and its placement rows, which are the two reads resolution needs.
#
# Process-local, like the round-robin counter. Unlike session affinity -- where
# a process-local map defeated the feature outright -- that is sufficient here:
# any process that has resolved this model once can keep resolving it, and
# under steady traffic every replica warms within a few requests. A shared
# cache would need Redis on the resolution path to protect against an outage of
# the other datastore, which is a worse trade than a cold process failing
# honestly.
_RESOLUTION_CACHE_LOCK = threading.Lock()
_RESOLUTION_CACHE: dict[str, tuple[float, dict[str, Any], list[dict[str, Any]]]] = {}


def _cache_resolution(
    name: str, entry: dict[str, Any], placements: list[dict[str, Any]]
) -> None:
    """Remember a SUCCESSFUL read, and prune expired entries while here.

    Pruning on write rather than never: the session-affinity map grew one entry
    per session forever, and this cache has the same shape. Bounded by the
    number of distinct store models actually routed to, which is small, and the
    prune keeps it to the ones routed to recently.
    """
    ttl = get_settings().serving_placement_cache_ttl_seconds
    if ttl <= 0:
        return
    now = time.monotonic()
    with _RESOLUTION_CACHE_LOCK:
        _RESOLUTION_CACHE[name] = (now, entry, placements)
        for cached_name, (stamped, _entry, _rows) in list(_RESOLUTION_CACHE.items()):
            if now - stamped > ttl:
                del _RESOLUTION_CACHE[cached_name]


def _cached_resolution(
    name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The last-known-good read for ``name``, or None when absent or expired."""
    ttl = get_settings().serving_placement_cache_ttl_seconds
    if ttl <= 0:
        return None
    with _RESOLUTION_CACHE_LOCK:
        cached = _RESOLUTION_CACHE.get(name)
        if cached is None:
            return None
        stamped, entry, placements = cached
        if time.monotonic() - stamped > ttl:
            del _RESOLUTION_CACHE[name]
            return None
    return entry, placements


def _read_catalog(
    name: str, catalog: ModelCatalog
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """``(entry, placements, from_cache)`` for ``name``.

    A successful read always wins and refreshes the cache; the cache is only
    consulted when the catalog cannot answer. The ABSENCE of a model is never
    cached -- a model that was unknown during an outage must not be remembered
    as unknown once the catalog returns.
    """
    try:
        entry = catalog.get(name)
        placements = list(catalog.list_placements_for_model(name))
    except CatalogUnavailableError:
        cached = _cached_resolution(name)
        if cached is None:
            raise PlacementNotFoundError(
                f"store model {name!r} cannot be resolved: the model catalog is "
                f"unreachable (DATABASE_URL is not configured) and this model has "
                f"not been resolved recently, so there is no last-known-good "
                f"placement to fall back on."
            ) from None
        logger.warning(
            "catalog unavailable: resolving %r from last-known-good placements", name
        )
        return cached[0], cached[1], True
    except Exception:  # noqa: BLE001 - a DB hiccup must not unroute a live model
        cached = _cached_resolution(name)
        if cached is None:
            raise PlacementNotFoundError(
                f"store model {name!r} cannot be resolved: the model catalog read "
                f"failed and this model has not been resolved recently, so there "
                f"is no last-known-good placement to fall back on."
            ) from None
        logger.warning(
            "catalog read failed: resolving %r from last-known-good placements",
            name,
            exc_info=True,
        )
        return cached[0], cached[1], True
    if entry is None:
        raise PlacementNotFoundError(
            f"store model {name!r} is not in the catalog; seed it first"
        )
    if placements:
        # Only a complete, positive read is worth remembering.
        _cache_resolution(name, entry, placements)
    return entry, placements, False


def _node_snapshots(catalog: ModelCatalog) -> list[dict[str, Any]]:
    """Every node's published snapshot, read ONCE per resolution.

    Both node rules below need this table -- liveness to demote a node that
    stopped reporting, drain to exclude one an operator took out -- and each
    used to fetch it for itself. That is two SELECTs on the hot path of every
    request, for one answer that cannot change between them.

    Best-effort, which is what lets the read move out here: an unreadable node
    table returns an empty list, and both rules degrade to no-ops on it exactly
    as they did when each swallowed its own failure. Routing is never withheld
    because liveness or drain state could not be established.
    """
    try:
        return list(catalog.list_node_snapshots())
    except Exception:  # noqa: BLE001 - node state is advisory, never a gate on routing
        logger.debug("could not read node snapshots", exc_info=True)
        return []


def _nodes_that_stopped_reporting(
    snapshots: Sequence[dict[str, Any]],
) -> frozenset[str]:
    """Node ids that published a capacity snapshot before and have stopped."""
    return stale_node_ids(snapshots)


def _drained_node_ids(snapshots: Sequence[dict[str, Any]]) -> frozenset[str]:
    """Node ids an operator has declared drained.

    Best-effort in the same way liveness is: an unreadable node table returns
    the empty set. The difference is what that costs. Failing to read liveness
    means traffic keeps going to a node that may be dead; failing to read a
    drain means traffic keeps going to a node the operator is taking out, which
    they will see and can retry. Neither is worth refusing to route over.
    """
    return frozenset(
        str(row.get("node_id") or "")
        for row in snapshots
        if row.get("drained_at") and row.get("node_id")
    )


def _exclude_drained_nodes(
    name: str, live: list[dict[str, Any]], snapshots: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop candidates on nodes an operator declared drained (#536).

    EXCLUSION, NOT DEMOTION -- the opposite of :func:`_prefer_live_nodes`, and
    the contrast is the point. Staleness is INFERRED: a node that stopped
    publishing may still be serving perfectly, so refusing the only replica
    over it would turn a reporting problem into an outage. A drain is
    DECLARED: an operator said to take this machine out of the rotation, and
    "unless it is the last one" is not a thing they asked for. A drain that
    silently kept serving the last replica would also make the acceptance
    criterion untestable -- the node never reports empty.

    So the last replica IS refused, with a reason that names the drain and both
    ways out. That is a deliberate, operator-caused unavailability, which is
    why it reads as a placement error rather than being logged and ignored.

    Applied only on the fresh path. The cached path exists for a catalog that
    cannot be read, and drain state lives in that same catalog -- so during an
    outage a drained node keeps receiving traffic. Stating that plainly is
    better than a check that silently cannot run.

    Rows with no ``node_id`` are never excluded: their owner is unknown, not
    drained.
    """
    drained = _drained_node_ids(snapshots)
    if not drained:
        return live
    admitting = [
        candidate
        for candidate in live
        if str(candidate.get("node_id") or "") not in drained
    ]
    if admitting:
        if len(admitting) != len(live):
            logger.info(
                "excluded %d placement(s) of %r on drained node(s) %s",
                len(live) - len(admitting),
                name,
                ", ".join(sorted(drained)),
            )
        return admitting
    raise PlacementNotReadyError(
        f"every live placement of store model {name!r} is on a drained node "
        f"({', '.join(sorted(drained))}). A drained node is excluded from "
        f"routing by an operator's request, including when it holds the last "
        f"replica -- resume the node, or deploy {name!r} on a node that is "
        f"still admitting."
    )


def _prefer_live_nodes(
    name: str, live: list[dict[str, Any]], snapshots: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop candidates whose owning node stopped reporting (#531).

    A node that is switched off stops republishing, and nothing else expires
    what it left behind: its rows stay ``ready`` with a live-looking endpoint,
    so the rotation keeps handing it a share of traffic forever.

    DEMOTION, NOT EXCLUSION. If every candidate is on a node that stopped
    reporting, all of them are kept and the request is attempted anyway. A
    stale snapshot proves the *reconciler* stopped publishing, which is not the
    same as the runtime being gone -- a crashed reconciler leaves llama-server
    serving, and #527 requires that an already-running model keep serving. So
    staleness is only ever used to prefer a better replica, never to refuse the
    only one. Where it bites is exactly the case #531 is about: a replica on a
    live node exists, and traffic should stop going to the dead machine.

    Rows with no ``node_id`` (written before ownership was tracked) are never
    demoted -- their owner is unknown, not dead.
    """
    stale = _nodes_that_stopped_reporting(snapshots)
    if not stale:
        return live
    on_live_nodes = [
        candidate for candidate in live if str(candidate.get("node_id") or "") not in stale
    ]
    if not on_live_nodes:
        logger.warning(
            "every live placement of %r is on a node that stopped reporting; "
            "routing to it anyway rather than refusing",
            name,
        )
        return live
    if len(on_live_nodes) != len(live):
        logger.info(
            "dropped %d placement(s) of %r on nodes that stopped reporting",
            len(live) - len(on_live_nodes),
            name,
        )
    return on_live_nodes


def resolve_store_profile(
    name: str,
    *,
    catalog: ModelCatalog | None = None,
    chooser: Callable[[Sequence[dict[str, Any]]], dict[str, Any]] | None = None,
    session_id: str | None = None,
) -> ModelProfile:
    """Build the ModelProfile that extracts against a live placement of ``name``.

    LOAD BALANCING (PR-C): a scaled model has several placement rows (one per
    replica, all sharing ``model_name``); this picks ONE live replica per call.
    The default pick is :func:`round_robin_choice` — a process-local rotation
    over the live replicas (see its docstring for the consistency model);
    tests inject a deterministic ``chooser`` instead. Dead replicas are
    skipped naturally: only rows with ``state="ready"`` and a non-empty
    endpoint are candidates, and the serving reconciler republishes every
    row's observed state each cycle, so a crashed replica leaves the rotation
    within one reconcile interval. A single-instance model has exactly one
    live row, so the pick is a no-op and behaviour is unchanged.

    SESSION AFFINITY: when ``session_id`` is given (and no explicit
    ``chooser`` is injected), the pick goes through
    :func:`session_affinity_choice` instead of a bare round-robin, so later
    turns of the same conversation land on the same replica and keep
    llama-server's prefix-KV cache warm. A ``session_id`` of ``None`` (the
    default) round-robins exactly as before — existing callers are
    unaffected.

    Raises :class:`PlacementNotFoundError` when the model is not in the catalog
    or has no placement at all, and :class:`PlacementNotReadyError` when
    deployments exist but none is serving yet. May raise
    ``CatalogUnavailableError`` when DATABASE_URL is not configured.
    """
    catalog = catalog if catalog is not None else ModelCatalog()
    entry, placements, from_cache = _read_catalog(name, catalog)
    if not placements:
        raise PlacementNotFoundError(
            f"No live placement for store model {name!r}. Deploy it first "
            f"(POST /v1/serving/deploy or `docie up {name}`), then retry."
        )
    live = [p for p in placements if _placement_is_live(p)]
    if not live:
        # No replica is servable — give an honest reason from the freshest row
        # (list_placements_for_model returns freshest-first).
        freshest = placements[0]
        state = str(freshest.get("state") or "")
        if state != "ready":
            raise PlacementNotReadyError(
                f"store model {name!r} placement is {state!r}, not ready — "
                f"wait for the deploy to finish or redeploy."
            )
        raise PlacementNotReadyError(
            f"store model {name!r} placement advertises no live endpoint — "
            f"wait for the deploy/reload to finish or redeploy."
        )
    if not from_cache:
        # Only on the fresh path: the cached path has no node table to read,
        # and withholding routing during a catalog outage is the failure #532
        # removed.
        #
        # Drain is applied BEFORE liveness, and the order matters: a drained
        # node must not come back through _prefer_live_nodes, whose "keep every
        # candidate rather than refuse the only one" fallback would otherwise
        # resurrect it the moment the remaining nodes also looked stale.
        #
        # One read for both rules: each used to fetch the node table itself,
        # which is two SELECTs per request for an answer that cannot change
        # between them.
        snapshots = _node_snapshots(catalog)
        live = _exclude_drained_nodes(name, live, snapshots)
        live = _prefer_live_nodes(name, live, snapshots)
    if len(live) == 1:
        placement = live[0]
    elif chooser is not None:
        placement = chooser(live)
    elif session_id:
        placement = session_affinity_choice(session_id, name, live)
    else:
        placement = round_robin_choice(name, live)
    if not from_cache:
        # Activity tracking is a catalog WRITE; with the catalog unreachable it
        # would only log another failure for a request that resolved fine.
        _record_activity_best_effort(name, catalog)
    contract = FAMILIES.get(str(entry.get("family") or ""))
    engine = str(placement.get("engine") or "")
    return ModelProfile(
        runtime=runtime_of_engine(engine),
        name=f"{STORE_PROFILE_PREFIX}{name}",
        # The model id sent upstream is the llama-server --alias, which is the
        # BASE store name (model_name) — NOT the record name. They are equal for
        # a single deploy, but a scaled replica's record is `<base>-2` while its
        # alias stays `<base>`, so routing to it with the record name would ask
        # for a model the server does not answer to.
        model=str(placement.get("model_name") or placement["name"]),
        base_url=str(placement.get("endpoint") or "").rstrip("/"),
        api_key="local-not-used",
        response_format_style=_resolve_style(placement, contract, engine),
        prompt_profile=contract.prompt_profile if contract else "strict_extraction_v1",
        vision=bool(contract.vision) if contract else False,
        stop_sequences=tuple(contract.stop_sequences) if contract else (),
        temperature=contract.default_temperature if contract else 0.0,
        # The family's generation tuning, not ModelProfile's bare defaults
        # (900/180s) -- profile_resolver.py's family-synthesis path already
        # carries these (guarding NuExtract3's 4096/600s requirement); this
        # sibling store: routing path never did, so a store-deployed
        # NuExtract3 silently ran capped at 900 tokens / timing out at 180s.
        max_tokens=contract.default_max_tokens if contract else 900,
        timeout_seconds=contract.default_timeout_seconds if contract else 180.0,
        deployment_slot_count=(
            placement["slot_count"] if isinstance(placement.get("slot_count"), int) else None
        ),
        # The replica this call picked, which nothing else in the profile
        # records: `name` and `model` are the same for every replica of a
        # model, by design. Carried so an extraction can say which machine
        # answered it -- the only client-side way to observe load spread
        # across a fleet, and the first thing worth knowing about a slow one.
        served_by_deployment=str(placement.get("name") or "") or None,
        served_by_node=str(placement.get("node_id") or "") or None,
    )


__all__ = [
    "ENGINE_DEFAULT_STYLE",
    "STORE_PROFILE_PREFIX",
    "PlacementError",
    "PlacementNotFoundError",
    "PlacementNotReadyError",
    "endpoint_is_loopback",
    "resolve_store_profile",
    "round_robin_choice",
    "session_affinity_choice",
]
