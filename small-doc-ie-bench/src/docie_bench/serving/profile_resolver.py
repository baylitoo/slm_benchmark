"""Resolve an extraction request to exactly one ``ModelProfile``.

This is the single routing seam shared by the sync API (``docie_bench.api``) and
the Inngest worker (``docie_bench.inngest.functions``). It reuses the gateway's
routing *primitive* (:func:`docie_bench.serving.gateway.resolve_profile` —
name-first, then unique upstream id, ambiguity-safe) but applies it over an
*enriched* table: the static ``configs/models.yaml`` profiles PLUS one synthesized
passthrough profile per **live** deployment (from the supervisor's
``deployments.json``). Routing to a live deployment is therefore the gateway
mechanism applied to the live-deployment registry, invoked in-process —
``OpenAICompatibleClient`` then forwards to that deployment's own runtime endpoint.

Precedence (see the PR design's ``extract_contract``):

1. ``deployment`` — must resolve to a LIVE deployment (``state == "ready"`` AND an
   ``endpoint``); otherwise REFUSE (never fall back to env).
2. ``model_profile`` — a ``models.yaml`` profile name/upstream id OR a
   live-deployment name; otherwise REFUSE.
3. neither — the honest default ``settings.default_model_profile`` loaded FROM
   ``models.yaml``. The env-derived profile is reached only as a labeled last
   resort (``name="env_fallback"``) when ``models.yaml`` is entirely absent.

Per-runtime served-id rule: ``llama-server`` answers to ``--alias`` and vLLM to
``--served-model-name=alias``, so the synthesized ``profile.model`` is
``spec.launch.alias`` for ``llamacpp``/``vllm`` and ``spec.launch.model`` for
``ollama``/``remote``. This is the #1 landmine: the "Auto"/store deploy path sets
``model=<GGUF filesystem path>``, so sending that as the model id would 400 the
upstream — the alias is the addressable served id.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from docie_bench.llm.model_profiles import ModelProfile, load_model_profiles
from docie_bench.serving.gateway import GatewayRoutingError
from docie_bench.serving.gateway import resolve_profile as gateway_resolve_profile
from docie_bench.serving.model_store import FAMILIES
from docie_bench.serving.paths import model_store_root, serving_home
from docie_bench.serving.placement_resolver import (
    STORE_PROFILE_PREFIX,
    PlacementError,
    resolve_store_profile,
    runtime_of_engine,
)
from docie_bench.serving.runtime import LifecycleState, RuntimeKind, RuntimeLaunchSpec
from docie_bench.serving.supervisor import DeploymentRecord, PersistentSupervisor
from docie_bench.settings import Settings, get_settings

logger = logging.getLogger("docie_bench.serving.profile_resolver")

DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")

# Runtimes whose served id is the launch *alias* (they are started with
# ``--alias`` / ``--served-model-name``); everything else answers to the model id.
_ALIAS_SERVED_RUNTIMES = frozenset({RuntimeKind.LLAMACPP, RuntimeKind.VLLM})


class ProfileResolutionError(ValueError):
    """A deployment / model_profile selector could not be resolved to a profile."""


@dataclass(frozen=True)
class _Traits:
    """The family traits inherited when synthesizing a profile from its family.

    Carries the template-sensitive traits (style / prompt / vision / stop) AND the
    generation params (temperature / max_tokens / timeout) so a family-synthesized
    profile runs with the family's intended tuning rather than bare ModelProfile
    defaults — e.g. NuExtract3 needs 4096 tokens, not the 900 default.
    """

    response_format_style: str
    prompt_profile: str
    vision: bool
    stop_sequences: tuple[str, ...] = ()
    temperature: float = 0.0
    max_tokens: int = 900
    timeout_seconds: float = 180.0
    reasoning_during_extraction: bool = False


def _default_live_deployments() -> list[DeploymentRecord]:
    """Read deployments FRESH from disk (uncached), returning typed records.

    A ``PersistentSupervisor`` loads ``deployments.json`` in ``__init__`` and never
    reloads, so a new one per call is an always-fresh, side-effect-free read
    (no ``_save``, no mkdir) — the same freshness rationale as
    ``serving_api._control_plane`` (which rebuilds ``ControlPlane.from_defaults``
    per request). Building the supervisor directly avoids the async
    ``ControlPlane`` facade (whose ``list_deployments`` returns JSON dicts, not the
    typed ``DeploymentRecord`` this module needs) and the planner/psutil setup.
    """
    supervisor = PersistentSupervisor(serving_home() / "deployments.json")
    return list(supervisor.list())


def _observed_stale_after_s() -> float:
    """How long a reconciler verdict stays trustworthy (3 cycles, min 30s).

    Mirrors the api's node-snapshot staleness gate: same env knob, same
    multiple, same floor — one policy for "the reconciler stopped talking".
    """
    try:
        interval = float(os.environ.get("DOCIE_SERVING_RECONCILE_INTERVAL", "10"))
    except ValueError:
        interval = 10.0
    if interval <= 0:
        interval = 10.0
    return max(3.0 * interval, 30.0)


def _is_live(record: DeploymentRecord) -> bool:
    """A deployment is selectable iff it is actually serving.

    ``state == READY`` is deliberately sticky (the reconciler keeps it as a
    was-ready high-water mark while it counts health misses), so state alone
    routes requests into a hung runtime for the full client timeout. Prefer
    the reconciler's computed verdict: a FRESH ``observed_phase`` is the
    truth ("hot" = probed healthy this cycle). Fall back to the state
    heuristic only when there is no fresh verdict (reconciler off/never ran —
    the DB-optional, reconciler-optional contract).
    """
    if record.observed_phase is not None and record.observed_at is not None:
        if time.time() - record.observed_at <= _observed_stale_after_s():
            return record.observed_phase == "hot" and bool(record.endpoint)
    return record.state == LifecycleState.READY and bool(record.endpoint)


def _served_id(launch: RuntimeLaunchSpec) -> str:
    """The id the upstream actually answers to (alias for llamacpp/vllm)."""
    if launch.runtime in _ALIAS_SERVED_RUNTIMES:
        return launch.alias
    return launch.model


def _match_yaml_profile(
    served_id: str, yaml_profiles: dict[str, ModelProfile]
) -> ModelProfile | None:
    """A models.yaml profile whose upstream ``model`` equals the served id.

    Deterministic (sorted by name) when several match (e.g. ``nux`` / ``nux_think``
    share ``nuextract3``) — only the template traits are inherited, the base_url is
    overridden with the deployment's own endpoint regardless.
    """
    matches = sorted(
        (profile for profile in yaml_profiles.values() if profile.model == served_id),
        key=lambda profile: profile.name,
    )
    return matches[0] if matches else None


def _store_family(name: str) -> str | None:
    """The deployment's family from the on-disk model-store index (no DB).

    ``StoreEntry.family`` is recorded in ``<serving_home>/models/index.json`` at
    seed/deploy time, so family/vision/generation inheritance needs no
    DATABASE_URL. Read the index file directly (not via ``ModelStore``, whose
    ``__init__`` mkdirs) to keep resolution side-effect-free. Best-effort: a
    missing/corrupt index or an absent entry yields ``None`` (fall back to the
    catalog).
    """
    index_path = model_store_root() / "index.json"
    try:
        if not index_path.is_file():
            return None
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # pragma: no cover - a disk hiccup must not break routing
        logger.warning("model-store index read failed for %r", name, exc_info=True)
        return None
    entry = data.get(name) if isinstance(data, dict) else None
    if not isinstance(entry, dict):
        return None
    family = entry.get("family")
    return str(family) if family else None


def _catalog_family(name: str) -> str | None:
    """The deployment's family from the Postgres catalog (best-effort; needs DB).

    Only consulted when the on-disk store entry is absent. No DATABASE_URL (unit
    tests) or a transient DB error must never break routing — it yields ``None``.
    """
    try:
        from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

        try:
            view = ModelCatalog().get(name)
        except CatalogUnavailableError:
            return None
    except Exception:  # pragma: no cover - a DB hiccup must not break routing
        logger.warning("model-catalog family lookup failed for %r", name, exc_info=True)
        return None
    if not view:
        return None
    family = view.get("family")
    return str(family) if family else None


def _family_traits(name: str) -> _Traits | None:
    """Traits from the deployment's store-entry family (on-disk store, then catalog).

    Family is read from the on-disk ``StoreEntry.family`` FIRST (no DATABASE_URL),
    falling back to the Postgres catalog only when the store entry is absent. The
    matched ``FamilyContract`` is the single source of truth for the family's
    template traits AND its generation defaults (temperature / max_tokens /
    timeout), so a family-synthesized profile carries the family's intended tuning
    instead of bare ModelProfile defaults. Best-effort: no family found -> ``None``
    (the caller then uses conservative defaults).
    """
    family_name = _store_family(name) or _catalog_family(name)
    if family_name is None:
        return None
    family = FAMILIES.get(family_name)
    if family is None:
        return None
    return _Traits(
        response_format_style=family.response_format_style,
        prompt_profile=family.prompt_profile,
        vision=family.vision,
        stop_sequences=family.stop_sequences,
        temperature=family.default_temperature,
        max_tokens=family.default_max_tokens,
        timeout_seconds=family.default_timeout_seconds,
        reasoning_during_extraction=family.reasoning_during_extraction,
    )


def _synthesize_profile(
    record: DeploymentRecord, yaml_profiles: dict[str, ModelProfile]
) -> ModelProfile:
    """Build a passthrough ModelProfile that routes to one live deployment.

    ``name`` is the deployment's own name (the honest label surfaced in the
    ExtractionResponse), ``base_url`` its live endpoint, ``model`` the per-runtime
    served id. Template traits (style / prompt / vision, and — when a whole profile
    matches — its tuning too) are inherited from a matching models.yaml profile,
    else the store-entry family, else conservative defaults.
    """
    launch = record.spec.launch
    served_id = _served_id(launch)
    base_url = (record.endpoint or "").rstrip("/")

    match = _match_yaml_profile(served_id, yaml_profiles)
    if match is not None:
        # Inherit the full matching profile (temperature/max_tokens/stop/style/…),
        # repointed at this deployment. Force passthrough — a matched profile could
        # in principle be an ocr/pipeline kind, which must not leak here.
        return replace(
            match,
            name=record.spec.name,
            model=served_id,
            base_url=base_url,
            kind="passthrough",
            max_tokens=launch.max_tokens or match.max_tokens,
            timeout_seconds=launch.timeout_seconds or match.timeout_seconds,
            deployment_slot_count=launch.n_parallel,
            runtime=match.runtime or launch.runtime.value,
        )

    traits = _family_traits(record.spec.name)
    if traits is None:
        traits = _Traits(
            response_format_style="openai_json_schema",
            prompt_profile="strict_extraction_v1",
            vision=False,
        )
    return ModelProfile(
        name=record.spec.name,
        model=served_id,
        base_url=base_url,
        api_key="local-not-used",
        response_format_style=traits.response_format_style,
        prompt_profile=traits.prompt_profile,
        vision=traits.vision,
        stop_sequences=traits.stop_sequences,
        temperature=traits.temperature,
        max_tokens=launch.max_tokens or traits.max_tokens,
        timeout_seconds=launch.timeout_seconds or traits.timeout_seconds,
        deployment_slot_count=launch.n_parallel,
        runtime=launch.runtime.value,
        # A policy option of its own, NOT `native_reasoning`: that one tells
        # `uses_native_reasoning` whether a template always thinks, and
        # answering yes for LFM3 would also change how the client treats
        # LFM2.5-2.6B's suppression. Two questions, two keys.
        options=(
            {"reasoning_during_extraction": True}
            if traits.reasoning_during_extraction
            else {}
        ),
    )


def _record_activity_if_cataloged(name: str) -> None:
    """Bump ``model_activity`` for the store model backing deployment ``name``.

    The ``deployment=`` and bare ``model_profile`` routes both address a live
    deployment by its ``deployments.json`` name — the same name the reconciler
    publishes ``ModelPlacement`` rows under. Without this, activity tracking
    only saw the explicit ``store:<name>`` convention, so a store model driven
    entirely through the Studio's own Chat/Vision/Extract UI (which sends the
    bare deployment name, see chat_api.py's docstring) never showed up in the
    activity tile — exactly the traffic an autoscale signal needs.

    Deliberately looks up ``ModelPlacement`` (keyed by DEPLOYMENT name), not
    ``ModelStoreEntry`` (keyed by STORE model name) — those are different
    namespaces, both caller-supplied, that only coincide by convention for an
    unscaled single-instance deploy. Querying the store table directly by
    deployment name would (a) misattribute activity to an unrelated store
    entry that happens to share the deployment's name, and (b) silently miss
    every scaled replica, whose deployment name is ``<base>-2`` while the
    store entry stays keyed under ``<base>`` alone. Recording under the
    placement's own ``model_name`` fixes both and aggregates correctly with
    ``resolve_store_profile``'s counts for the same store model. A deployment
    with no placement row, or one with ``model_name`` unset (a pure
    models.yaml deployment, not a store model), is silently skipped —
    mirroring ``_catalog_family``'s best-effort DB lookup.
    """
    try:
        from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog

        catalog = ModelCatalog()
        try:
            placement = catalog.get_placement(name)
        except CatalogUnavailableError:
            return
        if placement is None:
            return
        model_name = placement.get("model_name")
        if not model_name:
            return
        catalog.record_activity(str(model_name))
    except Exception:  # pragma: no cover - a DB hiccup must not break routing
        logger.debug("model-activity bump failed for %r", name, exc_info=True)


def _env_fallback_profile(settings: Settings) -> ModelProfile:
    """Last-resort profile from OPENAI_COMPAT_* env — reached only when models.yaml
    is entirely absent. Labeled ``env_fallback`` (never a real profile name) so the
    ExtractionResponse never mislabels an env-synthesized route as a config profile.
    """
    return ModelProfile(
        name="env_fallback",
        model=settings.openai_compat_model,
        base_url=settings.openai_compat_base_url.rstrip("/"),
        api_key=settings.openai_compat_api_key.get_secret_value(),
        response_format_style=settings.openai_compat_response_format_style,
        timeout_seconds=settings.openai_compat_timeout_seconds,
    )


def _profile_from_placement(
    row: Mapping[str, Any], yaml_profiles: dict[str, ModelProfile]
) -> ModelProfile | None:
    """A passthrough profile for a deployment running on ANOTHER node (#562).

    The ``deployment=`` and bare-name routes synthesize from the supervisor's
    ``deployments.json``, which on this process is one node's file -- so a
    deployment on any other machine resolves to nothing and the request is
    REFUSED, however healthy that deployment is. This builds the same profile
    from the deployment's ``model_placement`` row instead.

    Returns None unless the row is genuinely servable, so the route's contract
    ("must resolve to a LIVE deployment, otherwise refuse") is unchanged -- a
    row that is not ready, or carries no endpoint, is not a fallback.

    The local file still wins wherever it has an answer: it is fresher (the
    reconciler saves it every cycle with no database involved) and it carries
    launch detail a placement row does not.
    """
    if str(row.get("state") or "") != "ready":
        return None
    endpoint = str(row.get("endpoint") or "").rstrip("/")
    name = str(row.get("name") or "")
    if not endpoint or not name:
        return None
    # model_name is the launch alias for a store deploy, which is the id the
    # runtime actually answers to -- the same rule _synthesize_profile applies.
    served_id = str(row.get("model_name") or name)
    slot_count = row.get("slot_count")
    negotiated = row.get("negotiated_style")
    # The owning node's launch settings, as _synthesize_profile reads them.
    max_tokens = row.get("max_tokens") if isinstance(row.get("max_tokens"), int) else None
    timeout = row.get("timeout_seconds")
    timeout_seconds = float(timeout) if isinstance(timeout, (int, float)) else None
    # Which machine answers, so results attribute a remote deployment's work.
    node_id = str(row.get("node_id") or "") or None
    runtime = runtime_of_engine(row.get("engine"))

    match = _match_yaml_profile(served_id, yaml_profiles)
    if match is not None:
        return replace(
            match,
            name=name,
            model=served_id,
            base_url=endpoint,
            kind="passthrough",
            response_format_style=str(negotiated) if negotiated else match.response_format_style,
            max_tokens=max_tokens or match.max_tokens,
            timeout_seconds=timeout_seconds or match.timeout_seconds,
            deployment_slot_count=slot_count if isinstance(slot_count, int) else None,
            served_by_deployment=name,
            served_by_node=node_id,
            runtime=match.runtime or runtime,
        )
    traits = _family_traits(served_id)
    if traits is None:
        traits = _Traits(
            response_format_style="openai_json_schema",
            prompt_profile="strict_extraction_v1",
            vision=False,
        )
    return ModelProfile(
        name=name,
        model=served_id,
        base_url=endpoint,
        api_key="local-not-used",
        response_format_style=str(negotiated) if negotiated else traits.response_format_style,
        prompt_profile=traits.prompt_profile,
        vision=traits.vision,
        stop_sequences=traits.stop_sequences,
        temperature=traits.temperature,
        max_tokens=max_tokens or traits.max_tokens,
        timeout_seconds=timeout_seconds or traits.timeout_seconds,
        deployment_slot_count=slot_count if isinstance(slot_count, int) else None,
        served_by_deployment=name,
        served_by_node=node_id,
        runtime=runtime,
    )


def _profile_for_model_name(name: str, *, session_id: str | None) -> ModelProfile | None:
    """Resolve ``name`` as a store MODEL rather than a deployment record.

    Record names are minted since #530, so a model's own name is no longer the
    name of its first deployment. A caller naming the model therefore means
    "whichever replica is live", which is exactly what ``store:`` resolution
    answers -- load-balanced, session-affine, node-liveness aware, and backed
    by the last-known-good cache. This keeps ``deployment=<model>`` and a bare
    ``<model>`` working after minting, without them meaning "this one exact
    instance", which for a minted name is no longer something a caller could
    have known.

    Returns None when ``name`` is not a store model with a live placement, so
    the caller's own refusal still applies.
    """
    try:
        return resolve_store_profile(name, session_id=session_id)
    except PlacementError:
        return None
    except Exception:  # noqa: BLE001 - a lookup must not mask the real refusal
        logger.debug("store-model fallback failed for %r", name, exc_info=True)
        return None


def _profiles_on_other_nodes(
    known: Collection[str], yaml_profiles: dict[str, ModelProfile]
) -> dict[str, ModelProfile]:
    """Passthrough profiles for live deployments this process has no file for.

    Best-effort: an unreachable catalog yields nothing, so behaviour with no
    DATABASE_URL is exactly what it was.
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.placement_resolver import _drained_node_ids

    try:
        catalog = ModelCatalog()
        rows = catalog.list_placements()
        drained = _drained_node_ids(list(catalog.list_node_snapshots()))
    except CatalogUnavailableError:
        return {}
    except Exception:  # noqa: BLE001 - routing must not break on a DB hiccup
        logger.debug("could not list placements for fleet-wide routing", exc_info=True)
        return {}
    remote: dict[str, ModelProfile] = {}
    for row in rows:
        name = str(row.get("name") or "")
        if not name or name in known:
            continue
        # Same exclusions store: routing applies: an operator's drain, and a
        # deployment its owner reports unhealthy (None = not probed yet).
        if str(row.get("node_id") or "") in drained or row.get("health_ok") is False:
            continue
        profile = _profile_from_placement(row, yaml_profiles)
        if profile is not None:
            remote[name] = profile
    return remote


def build_profile_table(
    yaml_profiles: dict[str, ModelProfile],
    live: dict[str, DeploymentRecord],
) -> dict[str, ModelProfile]:
    """Merge the models.yaml table with one synthesized profile per live deployment.

    Live deployments are added last, so a deployment whose name equals a yaml
    profile name routes to the (running) deployment.
    """
    table: dict[str, ModelProfile] = dict(yaml_profiles)
    # Deployments on other nodes first, so a local record always wins: its file
    # is fresher and carries launch detail a placement row does not (#562).
    table.update(_profiles_on_other_nodes(live.keys(), yaml_profiles))
    for name, record in live.items():
        table[name] = _synthesize_profile(record, yaml_profiles)
    return table


def resolve_extraction_profile(
    *,
    deployment: str | None = None,
    model_profile: str | None = None,
    models_config_path: str | Path = DEFAULT_MODELS_CONFIG,
    deployments: Sequence[DeploymentRecord] | None = None,
    settings: Settings | None = None,
    session_id: str | None = None,
) -> ModelProfile:
    """Resolve one extraction request to a single ModelProfile (see module docstring).

    ``deployments`` is an injection seam for tests (a stub returning fabricated
    ``DeploymentRecord``s); production reads them fresh from disk. Raises
    :class:`ProfileResolutionError` on an unknown/not-ready explicit selector or a
    missing default — callers translate that to their surface (HTTP 400 / channel
    error). Never silently falls back to env for an explicit selector.

    ``session_id``, when given, is forwarded to the ``store:<name>`` replica
    pick (see ``placement_resolver.resolve_store_profile``) so repeat calls
    for the same conversation land on the same replica instead of
    round-robining turn to turn. It has no effect on any other resolution
    path (``deployment``, a plain ``model_profile``, or the default) — those
    are unaffected by this parameter, and omitting it reproduces the prior
    behavior exactly.
    """
    settings = settings or get_settings()
    path = Path(models_config_path)
    yaml_profiles = load_model_profiles(path) if path.exists() else {}
    records = list(deployments) if deployments is not None else _default_live_deployments()
    live = {record.spec.name: record for record in records if _is_live(record)}

    # (1) explicit deployment selector -> a live deployment or refuse.
    if deployment:
        record = live.get(deployment)
        if record is None:
            # Not on this node's disk -- it may be running on another (#562).
            remote = _profiles_on_other_nodes({}, yaml_profiles).get(deployment)
            if remote is not None:
                _record_activity_if_cataloged(deployment)
                return remote
            # Not a record name at all. Since #530 mints record names, the
            # model's own name is no longer one of them -- so a caller naming
            # the MODEL means "a live deployment of this", which is what
            # store: resolution answers (load-balanced, session-affine).
            by_model = _profile_for_model_name(deployment, session_id=session_id)
            if by_model is not None:
                return by_model
            raise ProfileResolutionError(
                f"deployment {deployment!r} is not a live (ready) deployment"
            )
        _record_activity_if_cataloged(deployment)
        return _synthesize_profile(record, yaml_profiles)

    # (1b) "store:<name>" -> the Postgres placement the deploy job recorded for a
    # store model (catalog-backed, so it works from any replica with DATABASE_URL
    # and carries the deploy-time negotiated response-format style). Sibling of
    # the deployments.json route above: same live-runtime target, different
    # source of truth. PlacementError propagates (richer than
    # ProfileResolutionError: callers map not-found/not-ready to 404/409) — an
    # explicit store: ref must never fall through to the yaml/env table.
    if model_profile and model_profile.startswith(STORE_PROFILE_PREFIX):
        return resolve_store_profile(
            model_profile[len(STORE_PROFILE_PREFIX) :], session_id=session_id
        )

    table = build_profile_table(yaml_profiles, live)

    # (2) explicit model_profile -> a config profile / upstream id / deployment name.
    if model_profile:
        try:
            resolved = gateway_resolve_profile(model_profile, table)
        except GatewayRoutingError as exc:
            # Same fallback as the `deployment=` route: the name may be a store
            # MODEL rather than a record, which since #530 is the normal way to
            # address "whatever replica is live" (#562).
            by_model = _profile_for_model_name(model_profile, session_id=session_id)
            if by_model is not None:
                return by_model
            raise ProfileResolutionError(exc.message) from exc
        if model_profile in live:
            _record_activity_if_cataloged(model_profile)
        return resolved

    # (3) default -> studio_default from models.yaml (honest label); env only as a
    # labeled last resort when models.yaml is entirely absent.
    default_name = settings.default_model_profile
    if default_name in table:
        return table[default_name]
    if not yaml_profiles:
        return _env_fallback_profile(settings)
    raise ProfileResolutionError(
        f"default model profile {default_name!r} is not defined in {path}"
    )


__all__ = [
    "ProfileResolutionError",
    "resolve_extraction_profile",
    "build_profile_table",
    "DEFAULT_MODELS_CONFIG",
]
