"""Resource tracker for the single-replica ``serving`` service (PR-2).

Measures what the sizing math needs and nothing else: node total/free RAM,
per-runtime-process RSS, and a calibrated per-model memory footprint. All
measurement happens **inside the serving container** (design doc §2) — a
number measured in the api container would describe the wrong cgroup — and is
published to Postgres by the reconciler so the api/Studio read a snapshot, not
a lie.

Node memory — and how Docker Desktop lies (design doc §2). Inside a container
``psutil.virtual_memory()`` reads the WSL2 VM's ``/proc/meminfo``: an elastic
total that says nothing about what THIS container may use. cgroup v2 numbers
(``/sys/fs/cgroup/memory.max`` / ``memory.current``) are authoritative — but
only when compose actually sets a limit; an unlimited cgroup reads the ``max``
sentinel and the only honest fallback is the VM view. So:

* cgroup-v2-first: a real ``memory.max`` limit wins, ``free = max - current``.
* ``memory.max == "max"`` (or no cgroup at all) => psutil VM fallback.
* every reading carries ``source: "cgroup" | "vm"`` so the UI can badge a VM
  number as soft instead of presenting it as truth.

Per-model footprint. The prediction reuses the planner's FORMULA but never its
input path (design doc fix #6): weights come from ``ModelStoreEntry.size_bytes``
or an on-disk ``stat`` of the GGUF — **never** the registry, whose ``plan()``
raises on store models::

    predicted = weights x quant_factor + kv_per_token x ctx x n_parallel + overhead

Calibration against reality: llama.cpp mmaps the GGUF, so RSS is low right
after load and climbs as pages fault in — calibrating from fresh RSS
under-counts and later over-commits the node. The tracker therefore records a
model's footprint only from STEADY-STATE samples (a run of consecutive
``hot`` observations whose RSS has stopped moving) and persists them per model
in sidecar files on the serving-state volume, so sizing improves over time and
survives restarts. A value only ever reaches the sidecar after passing that
stabilization gate, so once one exists it IS the working footprint —
``predicted`` is only ever used before a model has run long enough to
calibrate. (Historically this was ``max(observed_steady_rss, predicted)``,
reasoned as "never let a fresh RSS reading shrink the budget" — but that
conflated an early, still-ramping READING (correctly excluded by the gate
above and never written here) with an already-gated, stable OBSERVATION,
which should simply replace a formula guess, not just raise its floor. A
formula that overestimates a model's real footprint — e.g. the flat
per-token KV-cache constant below, which has no per-architecture awareness
— would otherwise pin the sizing engine to that overestimate forever, even
once the real, stable footprint is known and is smaller.)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from docie_bench.serving.paths import serving_home

logger = logging.getLogger(__name__)

# Default cgroup-v2 controller mount inside a container.
CGROUP_V2_ROOT = Path("/sys/fs/cgroup")

# The cgroup-v2 sentinel for "no limit configured": the number is meaningless
# for sizing, so the reader falls back to the VM view (flagged as soft).
_CGROUP_UNLIMITED_SENTINEL = "max"

# KV-cache bytes per context token per parallel slot. This is exactly the
# planner's formula constant (planner.py::_estimate_memory_gb prices 0.25 GiB
# per 4096-token context per concurrent slot => 65536 bytes/token) — reuse the
# FORMULA, not the plumbing (design doc §2/fix #6). A generic, family-blind
# ceiling: the right order of magnitude for a dense transformer with full
# multi-head attention on every layer, but a real overestimate for a hybrid
# architecture like LFM2 (see LFM2_KV_CACHE_BYTES_PER_TOKEN below) — kept as
# the fallback for every family that doesn't have a verified constant of its
# own, never removed.
KV_CACHE_BYTES_PER_TOKEN = 65_536

# LFM2/LFM2.5's real per-token KV-cache cost, derived from LiquidAI's own
# published config.json (verified against LFM2.5-350M/1.2B/2.6B directly):
# only a MINORITY of layers are "full_attention" (the rest are short gated
# convolutions with a small fixed window, carrying no growing KV state at
# all), and the attention layers use GQA (8 KV heads, not the full query-head
# count). bytes_per_token = 2 (K+V) x num_full_attention_layers x
# num_key_value_heads x head_dim x 2 (f16) -- computed per size:
#   350M  (16 layers,  6 attn, kv_heads=8, head_dim=64):  2*6*8*64*2  = 12,288
#   1.2B  (16 layers,  6 attn, kv_heads=8, head_dim=64):  2*6*8*64*2  = 12,288
#   2.6B  (30 layers,  8 attn, kv_heads=8, head_dim=64):  2*8*8*64*2  = 16,384
# 16,384 (the 2.6B figure, the largest/most conservative in the family) is
# used for the whole family rather than a per-size table -- a ~4x reduction
# from the generic constant, still never an underestimate for any size
# actually shipped. Applies to both `lfm2` (text) and `lfm2_vl` (adds a
# vision encoder/connector, priced separately via mmproj_bytes below, but the
# LLM backbone's own KV cache shape is unchanged).
LFM2_KV_CACHE_BYTES_PER_TOKEN = 16_384

# XHToken Spark-X2.5 (1.7B, ggml-org/llama.cpp#27868, merged 2026-09-06):
# a DIFFERENT hybrid shape than LFM2 -- sliding-window attention mixed with
# full attention, not conv layers, so this is not "zero KV state" the way
# LFM2's non-attention layers are. Derived from the model's own published
# config.json: 28 layers, only 7 tagged "full_attention" (the rest
# "sliding_attention", window=512), GQA with 2 KV heads, head_dim=256.
# bytes_per_token = 2 (K+V) x num_full_attention_layers x num_key_value_heads
# x head_dim x 2 (f16) = 2*7*2*256*2 = 14,336.
# The 21 sliding-window layers are NOT truly zero-cost like LFM2's conv
# layers -- each holds a real, bounded (window=512) KV state once past the
# window, independent of context length beyond it. Folding them into the
# ~0 approximation (same simplification LFM2 uses) is safe here because
# that bounded contribution tops out at ~21 MiB total (21 layers x 512
# tokens x 2 x 2 x 256 x 2 bytes) -- negligible next to RUNTIME_OVERHEAD_BYTES
# (512 MiB) already budgeted per instance, not a meaningful underestimate at
# any context length this framework actually deploys at.
SPARK2_5_KV_CACHE_BYTES_PER_TOKEN = 14_336

# LiquidAI LFM3 (1.7B text, and the same backbone under LFM3-VL-2B), from
# its published config.json: 24 layers -- 13 "conv" (fixed L_cache=7, no
# growing state), 5 "sliding_attention" (window=256) and 6 "full_attention" --
# GQA with 4 KV heads, head_dim=128. bytes_per_token = 2 (K+V) x 6 x 4 x 128
# x 2 (f16) = 12,288. The sliding layers top out at ~2.5 MiB total (5 x 256
# x 2 x 4 x 128 x 2), folded into the ~0 approximation like Spark-X2.5's.
LFM3_KV_CACHE_BYTES_PER_TOKEN = 12_288

# Family -> its own verified per-token KV-cache constant. A family absent
# here (including "openai_chat", shared by many non-hybrid dense-attention
# archs) falls back to the generic KV_CACHE_BYTES_PER_TOKEN ceiling --
# correct for those, since only a hybrid architecture with a family of its
# own (added specifically to carry this distinction, see model_store.FAMILIES)
# has a cheaper real cost worth tracking separately.
_FAMILY_KV_CACHE_BYTES_PER_TOKEN: dict[str, int] = {
    "lfm2": LFM2_KV_CACHE_BYTES_PER_TOKEN,
    "lfm2_vl": LFM2_KV_CACHE_BYTES_PER_TOKEN,
    "spark2_5": SPARK2_5_KV_CACHE_BYTES_PER_TOKEN,
    "lfm3": LFM3_KV_CACHE_BYTES_PER_TOKEN,
    "lfm3_vl": LFM3_KV_CACHE_BYTES_PER_TOKEN,
}


def _kv_cache_bytes_per_token(family: str | None) -> int:
    """The per-token KV-cache constant for ``family``, falling back to the
    generic constant for every family without a verified constant of its
    own (including ``None`` -- no family info available for this pricing)."""
    if family is None:
        return KV_CACHE_BYTES_PER_TOKEN
    return _FAMILY_KV_CACHE_BYTES_PER_TOKEN.get(family, KV_CACHE_BYTES_PER_TOKEN)


# Fixed llama-server runtime slab on top of weights + KV (arena, buffers;
# design doc §2 brackets it 0.3-0.5 GB — take the conservative top end).
RUNTIME_OVERHEAD_BYTES = 512 * 1024 * 1024

# llama-server's default --ctx-size when a deployment specifies none. This is
# the RUNTIME's own fallback — only correct for pricing a launch record that
# genuinely carries no context_length. Prospective sizing must NOT use it (see
# DEFAULT_DEPLOY_CONTEXT_LENGTH below).
DEFAULT_CONTEXT_LENGTH = 4096

# The context every DEPLOY path defaults to when the operator specifies none:
# studio_api.DeployRequest, functions.deploy handler, ControlPlane.up /
# serve_store_model and the docie CLI all import THIS constant, so the sizing
# engine pricing a prospective instance at DEFAULT_DEPLOY_CONTEXT_LENGTH is
# the same KV budget a default deploy will actually consume (65536 bytes/token
# x 4096 extra tokens = 256 MiB per instance would otherwise go unpriced).
DEFAULT_DEPLOY_CONTEXT_LENGTH = 8192

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# --------------------------------------------------------------- node memory


@dataclass(frozen=True)
class NodeMemory:
    """One node RAM reading, honest about where the numbers came from.

    ``reclaimable_bytes`` flags the page-cache adjustment applied to
    ``free_bytes`` (cgroup readings only; see :func:`read_cgroup_memory`): a
    non-zero value says "free was computed against the WORKING SET, not raw
    ``memory.current``" — 0 means no adjustment was applicable/measurable.
    """

    total_bytes: int
    free_bytes: int
    source: str  # "cgroup" (authoritative limit) | "vm" (soft: VM/host view)
    reclaimable_bytes: int = 0  # inactive_file page cache excluded from "used"
    #: The operator's soft budget, when one applied to this reading (#539).
    #: ``source`` still says whether the ceiling is kernel-enforced, so a
    #: ``"vm"`` reading with a budget is DocIE's own restraint on a host it
    #: does not control -- not a limit anything else will honour.
    budget_bytes: int | None = None
    #: This container's working set, kept even when ``free_bytes`` clamps to 0,
    #: so an over-budget node can say BY HOW MUCH instead of just "full".
    working_set_bytes: int | None = None
    #: The kernel-enforced limit (cgroup ``memory.max``), kept when a smaller
    #: budget replaces ``total_bytes``. None when nothing enforces a ceiling.
    ceiling_bytes: int | None = None

    @property
    def over_budget_bytes(self) -> int:
        """How far past the budget this node's working set already is."""
        if self.budget_bytes is None or self.working_set_bytes is None:
            return 0
        return max(self.working_set_bytes - self.budget_bytes, 0)


def _read_inactive_file_bytes(root: Path) -> int:
    """``inactive_file`` from ``memory.stat`` (0 when missing/corrupt).

    Best-effort by design: an authoritative ``memory.max`` limit must never be
    discarded because the reclaim adjustment could not be measured.
    """
    try:
        text = (root / "memory.stat").read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "inactive_file":
            try:
                return max(int(parts[1]), 0)
            except ValueError:
                return 0
    return 0


def read_cgroup_memory(root: Path = CGROUP_V2_ROOT) -> NodeMemory | None:
    """cgroup-v2 memory reading, or ``None`` when it cannot be authoritative.

    ``None`` means: no cgroup-v2 files (not in a container / cgroup v1), an
    unreadable controller, or ``memory.max`` holding the ``max`` sentinel (no
    limit configured => the cgroup ceiling is not a sizing denominator).
    ``memory.current`` is best-effort: missing/corrupt reads as 0 used rather
    than discarding an authoritative limit.

    Reclaimable page cache (PR-2 review fix): ``memory.current`` INCLUDES page
    cache, and llama.cpp mmaps multi-GB GGUFs — those file pages linger as
    cache long after an unload, so ``limit - current`` would keep reporting
    the node nearly full and wreck sizing. Standard cgroup-v2 working-set
    accounting subtracts the reclaimable file cache::

        working_set = memory.current - memory.stat:inactive_file
        free        = memory.max - working_set

    We deliberately subtract only ``inactive_file`` (not all of ``file``):
    ``active_file`` pages are recently referenced — e.g. the resident weights
    of a HOT model — and pricing them as free would over-commit the node;
    ``inactive_file`` is what the kernel reclaims first under pressure. The
    adjustment is flagged in the reading (``reclaimable_bytes``) so the
    published snapshot can say the number is reclaim-adjusted.
    """
    limit = read_cgroup_limit(root)
    if limit is None:
        return None
    # An unreadable memory.current reads as 0 used rather than discarding an
    # authoritative limit -- the documented contract above. The BUDGET path in
    # read_node_memory is deliberately stricter: with no kernel ceiling, an
    # unmeasurable working set means the budget cannot be exact, so it falls
    # back to capping the VM reading instead of inventing 0 usage.
    measured = read_cgroup_working_set(root)
    working_set, reclaimable = measured if measured is not None else (0, 0)
    return NodeMemory(
        total_bytes=limit,
        free_bytes=max(limit - working_set, 0),
        source="cgroup",
        reclaimable_bytes=reclaimable,
        working_set_bytes=working_set,
        ceiling_bytes=limit,
    )


def read_cgroup_limit(root: Path = CGROUP_V2_ROOT) -> int | None:
    """``memory.max`` as a usable ceiling, or ``None``.

    ``None`` covers both "no cgroup-v2 files" and the ``max`` sentinel, which
    for a CEILING are the same answer: there is no kernel-enforced number to
    size against.
    """
    try:
        raw_limit = (root / "memory.max").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if raw_limit == _CGROUP_UNLIMITED_SENTINEL:
        return None
    try:
        total = int(raw_limit)
    except ValueError:
        return None
    return total if total > 0 else None


def read_cgroup_working_set(root: Path = CGROUP_V2_ROOT) -> tuple[int, int] | None:
    """``(working_set, reclaimable)`` for THIS container, or ``None``.

    Split out from :func:`read_cgroup_memory` because the two halves fail
    independently, and #539 needs exactly that: a shared host often runs the
    container with no ``memory.max`` at all, and the old code returned ``None``
    for the whole reading on the sentinel -- before it ever looked at
    ``memory.current``. The ceiling was missing; the container's own usage was
    readable the entire time.

    That is what lets a soft budget be EXACT rather than a cap: with a budget
    supplying the ceiling and ``memory.current`` supplying the usage, a node
    with no kernel limit gets a real denominator instead of a host-wide VM
    reading that "says nothing about what THIS container may use".
    """
    try:
        current = int((root / "memory.current").read_text(encoding="ascii").strip())
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    # Never subtract more than what is actually accounted as used.
    reclaimable = min(_read_inactive_file_bytes(root), max(current, 0))
    return max(current - reclaimable, 0), reclaimable


def read_vm_memory() -> NodeMemory:
    """psutil view of the VM/host — the soft fallback, flagged ``source=vm``.

    ``psutil.virtual_memory().available`` already accounts for reclaimable
    cache, so no explicit adjustment applies (``reclaimable_bytes=0``).
    """
    import psutil

    virtual = psutil.virtual_memory()
    return NodeMemory(
        total_bytes=int(virtual.total),
        free_bytes=int(virtual.available),
        source="vm",
    )


def configured_budget_bytes() -> int | None:
    """The operator's soft budget for this node, or ``None`` (#539).

    THE SEAM. Every sizing decision reaches the budget through here, so making
    it catalog-backed makes a live edit reach the fit check, the gated restart,
    LRU/idle eviction and the published snapshot without touching any of them.

    Precedence and outage behaviour live in
    :mod:`docie_bench.serving.node_budget`: a catalog override wins, then this
    node's bootstrap setting, then nothing. An unreadable catalog reuses the
    last answer it gave rather than widening.
    """
    from docie_bench.serving.node_budget import resolve_budget

    try:
        return resolve_budget().budget_bytes
    except Exception:  # noqa: BLE001 - an unreadable knob must not break sizing
        return None


def read_node_memory(
    *,
    cgroup_root: Path = CGROUP_V2_ROOT,
    vm_reader: Callable[[], NodeMemory] = read_vm_memory,
    budget_bytes: int | None = None,
) -> NodeMemory:
    """cgroup-v2-first node memory; VM fallback is flagged, never silent.

    With a soft budget (#539) the ceiling becomes ``min(cgroup limit, budget)``
    -- and the budget alone when there is no cgroup limit, which on a shared
    host is the only safe denominator: free host RAM belongs to whichever
    co-tenant asks for it next, so sizing against it admits a model into memory
    another application is about to need and lets the OOM killer pick the loser.

    Three cases, only the last inexact:

    * a cgroup limit, budget or not -- exact, kernel-enforced.
    * no cgroup limit but a readable ``memory.current``, with a budget -- exact,
      enforced by DocIE alone, so it stays ``source="vm"``.
    * no cgroup files at all (a bare dev host) -- the VM reading CAPPED at the
      budget. Inexact: a host-wide "used" includes co-tenants and cannot be
      subtracted from DocIE's own allowance, so this bounds the denominator
      without tracking DocIE's share.
    """
    budget = budget_bytes if budget_bytes is not None else configured_budget_bytes()

    # 1. A kernel-enforced ceiling. Delegated, so its documented degradation
    #    (an unreadable memory.current reads as 0 used rather than throwing
    #    away an authoritative limit) stays in one place.
    reading = read_cgroup_memory(cgroup_root)
    if reading is not None:
        if budget is None or budget >= reading.total_bytes:
            # A budget at or above the hard ceiling changes no number, but it
            # is still recorded so the Studio can show what was asked for.
            return replace(reading, budget_bytes=budget)
        working_set = reading.working_set_bytes or 0
        return replace(
            reading,
            total_bytes=budget,
            free_bytes=max(budget - working_set, 0),
            budget_bytes=budget,
        )

    # 2. No ceiling, but this container's own usage is readable and a budget
    #    supplies the missing denominator. Exact, and the case that matters on
    #    a shared host. Stays "vm": nothing but DocIE enforces it.
    if budget is not None:
        measured = read_cgroup_working_set(cgroup_root)
        if measured is not None:
            working_set, reclaimable = measured
            return NodeMemory(
                total_bytes=budget,
                free_bytes=max(budget - working_set, 0),
                source="vm",
                reclaimable_bytes=reclaimable,
                budget_bytes=budget,
                working_set_bytes=working_set,
            )

    # 3. No cgroup files at all. The VM reading, capped: a host-wide "used"
    #    counts co-tenants and cannot be subtracted from DocIE's own
    #    allowance, so the budget bounds the denominator without pretending to
    #    know DocIE's share.
    reading = vm_reader()
    if budget is None:
        return reading
    return replace(
        reading,
        total_bytes=min(reading.total_bytes, budget),
        free_bytes=min(reading.free_bytes, budget),
        budget_bytes=budget,
    )


# ---------------------------------------------------------- per-process RSS


def process_rss(pid: int) -> int:
    """RSS of one live process; a vanished/unreadable process reads as 0.

    The single RSS sampler for the serving service — the reconciler's
    per-deployment sampling is consolidated here (PR-2) so every consumer
    prices a process the same way.
    """
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:  # noqa: BLE001 - NoSuchProcess/AccessDenied => unmeasurable
        return 0


# ------------------------------------------------------- predicted footprint


def predict_footprint_bytes(
    weights_bytes: int,
    *,
    context_length: int | None = None,
    n_parallel: int = 1,
    quant_factor: float = 1.0,
    mmproj_bytes: int = 0,
    overhead_bytes: int = RUNTIME_OVERHEAD_BYTES,
    family: str | None = None,
) -> int:
    """The planner FORMULA priced from store/on-disk weights (design doc §2).

    ``predicted = weights x quant_factor + kv_per_token x ctx x n_parallel +
    overhead (+ mmproj for vision families)``. ``quant_factor`` is ~1.0 for a
    GGUF already at its target quantization (the file IS the resident
    weights); it exists for callers pricing a hypothetical re-quantization.
    ``family`` picks the per-token KV-cache constant (see
    ``_kv_cache_bytes_per_token``) -- ``None`` (a caller with no family info,
    e.g. the registry-manifest planner path) keeps the generic constant,
    byte-for-byte the same as before this parameter existed.
    """
    if weights_bytes < 0:
        raise ValueError("weights_bytes must be non-negative")
    if quant_factor <= 0:
        raise ValueError("quant_factor must be positive")
    context = (
        context_length
        if context_length is not None and context_length > 0
        else DEFAULT_CONTEXT_LENGTH
    )
    slots = max(1, n_parallel)
    kv_cache = _kv_cache_bytes_per_token(family) * context * slots
    return int(weights_bytes * quant_factor) + kv_cache + overhead_bytes + max(0, mmproj_bytes)


def predicted_footprint_for_model(
    *,
    size_bytes: int | None,
    model_path: str | None = None,
    context_length: int | None = None,
    n_parallel: int = 1,
    quant_factor: float = 1.0,
    mmproj_bytes: int = 0,
    family: str | None = None,
) -> int | None:
    """Predicted footprint with the PR-2 weights contract: store size or stat.

    Weights come from ``ModelStoreEntry.size_bytes`` when the caller has a
    catalog row, else an on-disk ``stat`` of the GGUF — NEVER the registry
    manifest, which does not know store models (design doc fix #6). ``None``
    when the weights are unknowable (no size, no readable file): the caller
    must treat the model as unpriceable rather than pretend a number.
    """
    weights = size_bytes
    if weights is None and model_path:
        try:
            weights = Path(model_path).stat().st_size
        except OSError:
            return None
    if weights is None or weights <= 0:
        return None
    return predict_footprint_bytes(
        weights,
        context_length=context_length,
        n_parallel=n_parallel,
        quant_factor=quant_factor,
        mmproj_bytes=mmproj_bytes,
        family=family,
    )


def footprint_bytes(predicted: int, observed_steady_rss: int | None) -> int:
    """The calibrated working footprint.

    ``observed_steady_rss`` only ever arrives here after
    ``ResourceTracker._calibrate`` has already gated it through N consecutive
    ``hot`` cycles with a stable (non-climbing) RSS delta -- it is ground
    truth, not a still-ramping mmap read, so it REPLACES the formula's guess
    rather than merely raising a floor under it. ``predicted`` is used as-is
    only before a model has run long enough to produce a calibrated value.
    """
    return predicted if observed_steady_rss is None else observed_steady_rss


# Calibration-key scheme version. v1 keyed on the file BASENAME — but the
# canonical store names EVERY model's weights ``model.gguf``
# (<root>/<name>/model.gguf), so v1 collapsed all store models into ONE shared
# calibration entry and poisoned sizing across models. The prefix versions the
# scheme so pre-v2 sidecars can never be read again (FootprintStore purges
# them on sight).
_FOOTPRINT_KEY_PREFIX = "v2-"


def footprint_key(model: str) -> str:
    """Stable per-MODEL calibration key from a launch model reference.

    Keyed by the FULL reference (path), never the bare basename: uniqueness
    comes from a digest of the whole string, so ``<root>/a/model.gguf`` and
    ``<root>/b/model.gguf`` — distinct store models with identical basenames —
    calibrate independently. Two deployments launching the SAME path still
    share one calibration. The basename is kept in the key (when
    filesystem-safe) purely so sidecar files stay human-readable; a hostile
    name degrades to digest-only and can never traverse out of the footprints
    directory.
    """
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:16]
    name = Path(model).name if model else ""
    if name and _SAFE_NAME.match(name):
        return f"{_FOOTPRINT_KEY_PREFIX}{name}-{digest}"
    return f"{_FOOTPRINT_KEY_PREFIX}sha256-{digest}"


# ------------------------------------------------------ persisted footprints

# Directories whose legacy (pre-v2) sidecars were already purged this process.
# The purge is a one-time migration sweep per directory, not an invariant to
# re-establish on every construction: the api builds a FootprintStore per
# sizing request (every UI poll), and re-listing the directory each time is
# pure waste — nothing writes pre-v2 keys anymore. A lost race between two
# threads is harmless (the purge is idempotent).
_PURGED_FOOTPRINT_DIRS: set[Path] = set()


class FootprintStore:
    """Per-model observed steady-state RSS, persisted on the serving volume.

    One tiny JSON sidecar per model under ``<serving-home>/footprints/``
    (atomic single-key ``os.replace`` writes — the recency.py pattern), so
    calibration is DB-optional, survives restarts, and has exactly one writer
    (the tracker inside the single-replica serving service). ``record_steady``
    keeps the MAX of steady-state samples: successive steady readings can
    still creep up as stragglers page in, and sizing must stay conservative.
    Everything is best-effort — a disk hiccup must never fail a reconcile.

    Methods take the raw MODEL REFERENCE (launch model path) and derive the
    sidecar name via :func:`footprint_key` exactly once. Pre-v2 sidecars
    (basename-keyed — one shared ``model.gguf`` entry for every store model,
    i.e. cross-model-poisoned data) are purged on construction so they can
    never leak into sizing again.
    """

    def __init__(self, home: Path | None = None) -> None:
        self._directory = (home if home is not None else serving_home()) / "footprints"
        # One migration sweep per directory per process (see _PURGED_FOOTPRINT_DIRS):
        # per-request constructions must not re-scan the directory every poll.
        if self._directory not in _PURGED_FOOTPRINT_DIRS:
            self._purge_legacy_keys()
            _PURGED_FOOTPRINT_DIRS.add(self._directory)

    @property
    def directory(self) -> Path:
        return self._directory

    def get(self, model: str) -> int | None:
        """Last calibrated steady-state RSS for ``model`` (None = never observed)."""
        path = self._directory / footprint_key(model)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rss = int(payload["rss_bytes"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return rss if rss > 0 else None

    def record_steady(self, model: str, rss_bytes: int) -> None:
        """Persist one steady-state sample (monotonic max; best-effort)."""
        if rss_bytes <= 0:
            return
        current = self.get(model)
        if current is not None and current >= rss_bytes:
            return
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            target = self._directory / footprint_key(model)
            temporary = self._directory / f".{target.name}.tmp"
            temporary.write_text(
                json.dumps(
                    {"rss_bytes": int(rss_bytes), "updated": time.time()}, sort_keys=True
                ),
                encoding="utf-8",
            )
            os.replace(temporary, target)
        except OSError:  # pragma: no cover - disk hiccup must not fail a cycle
            logger.warning("could not persist footprint for %r", model, exc_info=True)

    def _purge_legacy_keys(self) -> None:
        """Delete every pre-v2 sidecar (and stray tmp) — best-effort.

        v1 keys were file basenames, which the canonical store collapses to a
        single shared ``model.gguf`` entry across ALL models: that data is
        cross-model poisoned by construction, so it is invalidated (deleted),
        never migrated — there is no way to know which model wrote it.
        """
        try:
            entries = list(self._directory.iterdir())
        except OSError:  # missing directory: nothing to purge
            return
        for entry in entries:
            if not entry.name.startswith(_FOOTPRINT_KEY_PREFIX):
                with contextlib.suppress(OSError):
                    entry.unlink()


# --------------------------------------------------------------- the tracker


class Observation(Protocol):
    """What the tracker needs from one reconciler observation (duck-typed to
    avoid a resources->reconciler import cycle)."""

    @property
    def name(self) -> str: ...

    @property
    def phase(self) -> str: ...

    @property
    def rss_bytes(self) -> int: ...

    @property
    def model(self) -> str: ...


@dataclass(frozen=True)
class NodeSnapshot:
    """The single-row ``serving_node`` payload published each reconcile cycle."""

    total_bytes: int
    free_bytes: int
    source: str  # "cgroup" | "vm" — the UI's soft-number badge input
    sum_rss_bytes: int  # sum of live (hot/loading) runtime RSS this cycle
    # Reclaimable page cache excluded from "used" when computing free_bytes
    # (cgroup working-set accounting; 0 = no adjustment applied). Published so
    # readers know the free number is reclaim-adjusted, not raw memory.current.
    reclaimable_bytes: int = 0
    #: Budget detail for the Studio (#539). ``budget_bytes`` is the budget in
    #: force, ``budget_source`` where it came from
    #: (catalog/catalog_cache/setting/none) and ``budget_stale`` whether the
    #: catalog could not be read.
    ceiling_bytes: int | None = None
    working_set_bytes: int | None = None
    budget_bytes: int | None = None
    budget_source: str | None = None
    budget_stale: bool | None = None


class ResourceTracker:
    """Per-cycle node snapshot + steady-state footprint calibration.

    Fed the reconciler's observations each cycle (outside the supervisor lock
    — everything here is measurement, never mutation). Calibration rules:

    * ``loading``-phase samples are NEVER recorded — that is the mmap ramp the
      design explicitly excludes (RSS is still climbing as pages fault in).
    * a ``hot`` sample counts only after ``steady_hot_cycles`` consecutive hot
      observations AND once RSS has stopped moving (relative delta vs the
      previous cycle within ``stability_fraction``) — early-hot cycles are
      still ramping even though health already passes.
    * any non-hot observation resets that deployment's streak.
    """

    def __init__(
        self,
        *,
        memory_reader: Callable[[], NodeMemory] | None = None,
        footprints: FootprintStore | None = None,
        steady_hot_cycles: int = 6,
        stability_fraction: float = 0.02,
    ) -> None:
        if steady_hot_cycles < 2:
            # A single hot sample has no previous reading to prove stability.
            raise ValueError("steady_hot_cycles must be at least 2")
        if not 0 < stability_fraction < 1:
            raise ValueError("stability_fraction must be in (0, 1)")
        self._memory_reader = memory_reader if memory_reader is not None else read_node_memory
        self.footprints = footprints if footprints is not None else FootprintStore()
        self.steady_hot_cycles = steady_hot_cycles
        self.stability_fraction = stability_fraction
        self._hot_streak: dict[str, int] = {}
        self._previous_rss: dict[str, int] = {}

    def observe_cycle(self, observations: Sequence[Observation]) -> NodeSnapshot:
        """Fold one cycle's observations: calibrate, then snapshot the node."""
        self._calibrate(observations)
        memory = self._memory_reader()
        sum_rss = sum(
            observed.rss_bytes
            for observed in observations
            if observed.phase in {"hot", "loading"} and observed.rss_bytes > 0
        )
        budget_source: str | None = None
        budget_stale: bool | None = None
        if memory.budget_bytes is not None:
            try:
                from docie_bench.serving.node_budget import resolve_budget

                resolution = resolve_budget()
                budget_source, budget_stale = resolution.source, resolution.stale
            except Exception:  # noqa: BLE001 - provenance must never break the snapshot
                logger.debug("budget provenance unavailable", exc_info=True)
        return NodeSnapshot(
            total_bytes=memory.total_bytes,
            free_bytes=memory.free_bytes,
            source=memory.source,
            sum_rss_bytes=sum_rss,
            reclaimable_bytes=memory.reclaimable_bytes,
            ceiling_bytes=memory.ceiling_bytes,
            working_set_bytes=memory.working_set_bytes,
            budget_bytes=memory.budget_bytes,
            budget_source=budget_source,
            budget_stale=budget_stale,
        )

    def footprint_for(self, model: str, predicted: int) -> int:
        """Calibrated working footprint -- see ``footprint_bytes``."""
        return footprint_bytes(predicted, self.footprints.get(model))

    def _calibrate(self, observations: Iterable[Observation]) -> None:
        seen: set[str] = set()
        for observed in observations:
            seen.add(observed.name)
            if observed.phase != "hot" or observed.rss_bytes <= 0:
                # Loading (mmap ramp), cold, evicted, failed: never a
                # calibration sample, and any streak restarts from zero.
                self._hot_streak.pop(observed.name, None)
                self._previous_rss.pop(observed.name, None)
                continue
            previous = self._previous_rss.get(observed.name)
            streak = self._hot_streak.get(observed.name, 0) + 1
            self._hot_streak[observed.name] = streak
            self._previous_rss[observed.name] = observed.rss_bytes
            if previous is None or streak < self.steady_hot_cycles:
                continue  # not enough consecutive hot samples to call it steady
            if abs(observed.rss_bytes - previous) > self.stability_fraction * previous:
                continue  # still climbing: pages are faulting in
            self.footprints.record_steady(observed.model, observed.rss_bytes)
        # Forget deployments that no longer exist.
        for stale in set(self._hot_streak) - seen:
            del self._hot_streak[stale]
        for stale in set(self._previous_rss) - seen:
            del self._previous_rss[stale]


# ----------------------------------------------------------------- publish


def _can_pull() -> bool:
    from docie_bench.serving.materialize import can_pull

    try:
        return can_pull()
    except Exception:  # noqa: BLE001 - never break the reconcile cycle
        return False


def _local_store_models() -> list[str]:
    """Names in THIS node's blob store (#562).

    Published with the snapshot so a reader can tell which nodes can actually
    serve a model: `model_store_entry` is global, the blobs are not. An
    unreadable store reports nothing rather than failing the publish -- the
    cycle must not depend on it.
    """
    from docie_bench.serving.model_store import ModelStore
    from docie_bench.serving.paths import model_store_root

    try:
        return [entry.name for entry in ModelStore(model_store_root()).list()]
    except Exception:  # noqa: BLE001 - never break the reconcile cycle
        logger.debug("could not list the local model store", exc_info=True)
        return []


def _local_model_footprints(home: Path | None = None) -> dict[str, dict[str, int]]:
    """Per store model on THIS node: calibrated steady RSS and mmproj size.

    Both are node-local (footprint sidecars, the projector file), so they are
    published with the snapshot for central sizing (#664 B5). Best-effort.
    """
    from docie_bench.serving.model_store import ModelStore
    from docie_bench.serving.paths import model_store_root

    try:
        entries = ModelStore(model_store_root()).list()
        footprints = FootprintStore(home)
    except Exception:  # noqa: BLE001 - never break the reconcile cycle
        logger.debug("could not read local footprints", exc_info=True)
        return {}
    out: dict[str, dict[str, int]] = {}
    for entry in entries:
        measured: dict[str, int] = {}
        rss = footprints.get(entry.model_path.as_posix()) or footprints.get(
            str(entry.model_path)
        )
        if rss:
            measured["steady_rss_bytes"] = rss
        if entry.mmproj_path is not None:
            with contextlib.suppress(OSError):
                measured["mmproj_bytes"] = entry.mmproj_path.stat().st_size
        if measured:
            out[entry.name] = measured
    return out


def publish_snapshot_via_catalog(snapshot: NodeSnapshot) -> None:
    """Default snapshot publisher: per-node upsert, best-effort, DB-optional.

    With no ``DATABASE_URL`` (or a DB hiccup) the publish is SKIPPED and the
    cycle goes on — the repair loop must never depend on Postgres (design doc
    fix #8); the api then reports the observed surface as unavailable instead
    of serving a stale number.

    This is the only path that resolves the node id, which is why it is also the
    only path that may generate one: ``serving_home()`` is shared with the api
    container, and an api-role process minting an id there would give one
    machine two identities (#529).
    """
    from docie_bench.serving.catalog import CatalogUnavailableError, ModelCatalog
    from docie_bench.serving.node_identity import resolve_node_id

    try:
        ModelCatalog().publish_node_snapshot(
            node_id=resolve_node_id(),
            store_models=_local_store_models(),
            repository_pull=_can_pull(),
            model_footprints=_local_model_footprints(),
            total_bytes=snapshot.total_bytes,
            free_bytes=snapshot.free_bytes,
            source=snapshot.source,
            sum_rss_bytes=snapshot.sum_rss_bytes,
            reclaimable_bytes=snapshot.reclaimable_bytes,
            ceiling_bytes=snapshot.ceiling_bytes,
            working_set_bytes=snapshot.working_set_bytes,
            effective_budget_bytes=snapshot.budget_bytes,
            budget_source=snapshot.budget_source,
            budget_stale=snapshot.budget_stale,
        )
    except CatalogUnavailableError:
        logger.debug("no DATABASE_URL: node snapshot not published this cycle")
    except Exception:  # noqa: BLE001 - a DB hiccup must never break the cycle
        logger.warning("could not publish serving node snapshot", exc_info=True)


__all__ = [
    "CGROUP_V2_ROOT",
    "DEFAULT_CONTEXT_LENGTH",
    "DEFAULT_DEPLOY_CONTEXT_LENGTH",
    "KV_CACHE_BYTES_PER_TOKEN",
    "LFM2_KV_CACHE_BYTES_PER_TOKEN",
    "LFM3_KV_CACHE_BYTES_PER_TOKEN",
    "SPARK2_5_KV_CACHE_BYTES_PER_TOKEN",
    "RUNTIME_OVERHEAD_BYTES",
    "FootprintStore",
    "NodeMemory",
    "NodeSnapshot",
    "Observation",
    "ResourceTracker",
    "footprint_bytes",
    "footprint_key",
    "predict_footprint_bytes",
    "predicted_footprint_for_model",
    "process_rss",
    "publish_snapshot_via_catalog",
    "read_cgroup_memory",
    "read_node_memory",
    "read_vm_memory",
]
