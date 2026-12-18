"""Hugging Face Hub client for direct GGUF seeding — no Ollama in the path.

The Ollama seed constrained the catalog to what Ollama's own hub mirrors
(namespaced refs like ``LiquidAI/lfm2.5-350m``, a subset of the provider's
actual HF collection). This module talks to the Hub directly, the same way
``llama-server -hf owner/Repo-GGUF:Q4_K_M`` does — but downloads into the
canonical model store so sizing, families, calibration and placement all keep
working unchanged.

Surface:

* :func:`list_repo_ggufs` — the repo's GGUF files with parsed quant labels,
  sizes, and mmproj detection (backs the Studio's quant picker).
* :func:`pick_gguf` — choose one file for a requested quant (or a sensible
  default), with an error that lists what IS available.
* :func:`download_file` — streaming download with a progress callback (the
  seed job forwards it to the realtime ``progress`` topic).
* :func:`list_collection` — a provider-curated HF collection's model repos
  (backs "seed a whole collection" in the Studio).

Auth: ``HF_TOKEN`` (or ``HUGGING_FACE_HUB_TOKEN``) is attached when present so
gated/private repos work; anonymous access covers the common public case.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from docie_bench.serving.resources import DEFAULT_DEPLOY_CONTEXT_LENGTH

logger = logging.getLogger("docie_bench.serving.hf_hub")

HF_BASE = "https://huggingface.co"

# Preferred default quants when the caller doesn't specify one: a pragmatic
# CPU-quality ladder (best first).
DEFAULT_QUANT_PREFERENCE = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0", "F16")

_QUANT_RE = re.compile(r"(?i)\b(iq\d[a-z0-9_]*|q\d[a-z0-9_]*|f16|f32|bf16)\b")
_MULTIPART_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

ProgressCallback = Callable[[int, int | None], Awaitable[None]]


class HfHubError(Exception):
    """A Hub request failed or a repo has no usable GGUF."""


@dataclass(frozen=True)
class HfGgufFile:
    filename: str
    size_bytes: int | None
    quant: str | None
    is_mmproj: bool
    is_multipart: bool


def hf_headers() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def parse_quant(filename: str) -> str | None:
    """The quant label embedded in a GGUF filename (``...Q4_K_M.gguf`` -> Q4_K_M)."""
    stem = filename.rsplit("/", 1)[-1]
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    matches = _QUANT_RE.findall(stem)
    return matches[-1].upper() if matches else None


def default_store_name(repo: str, quant: str | None = None) -> str:
    """A store-name suggestion from a repo id (``LiquidAI/LFM2.5-350M-GGUF`` ->
    ``lfm2.5-350m``); the UI prefills it, the user can override."""
    tail = repo.rsplit("/", 1)[-1].lower()
    tail = re.sub(r"(?i)[-_.]?gguf$", "", tail)
    if quant:
        tail = f"{tail}-{quant.lower()}"
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-.")
    return cleaned or "model"


def _gguf_from_sibling(sibling: dict[str, Any]) -> HfGgufFile | None:
    filename = str(sibling.get("rfilename") or "")
    if not filename.lower().endswith(".gguf"):
        return None
    size = sibling.get("size")
    return HfGgufFile(
        filename=filename,
        size_bytes=int(size) if isinstance(size, (int, float)) else None,
        quant=parse_quant(filename),
        is_mmproj="mmproj" in filename.lower(),
        is_multipart=bool(_MULTIPART_RE.search(filename)),
    )


async def list_repo_ggufs(repo: str, *, client: httpx.AsyncClient) -> list[HfGgufFile]:
    """The repo's GGUF files (``?blobs=true`` so sizes come back too)."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise HfHubError(f"invalid Hugging Face repo id {repo!r} (expected owner/name)")
    url = f"{HF_BASE}/api/models/{repo}?blobs=true"
    try:
        response = await client.get(url, headers=hf_headers(), timeout=20.0)
    except httpx.RequestError as exc:
        raise HfHubError(f"Hugging Face Hub is unreachable: {exc}") from exc
    if response.status_code == 404:
        raise HfHubError(f"repo {repo!r} does not exist on the Hugging Face Hub")
    if response.status_code in (401, 403):
        # The Hub answers 401 for a NONEXISTENT repo when unauthenticated (it
        # won't leak existence), so this is ambiguous by design — say so.
        raise HfHubError(
            f"repo {repo!r} was refused by the Hub: either the id has a typo "
            "(check the exact repo name), or it is gated/private — in that "
            "case set HF_TOKEN on the api and serving services"
        )
    if response.status_code >= 400:
        raise HfHubError(f"Hub returned HTTP {response.status_code} for {repo!r}")
    payload = response.json()
    siblings = [s for s in payload.get("siblings", []) if isinstance(s, dict)]
    files = [
        gguf for sibling in siblings if (gguf := _gguf_from_sibling(sibling)) is not None
    ]
    if not files:
        # A safetensors checkpoint is usually an ENCODER (GLiNER/GLiNER2,
        # classifiers) — those are not llama.cpp-servable at all and belong to
        # the encoder runtime, not the GGUF store. Route the user there
        # instead of sending them hunting for a -GGUF repo that can't exist.
        has_safetensors = any(
            str(s.get("rfilename", "")).endswith(".safetensors") for s in siblings
        )
        if has_safetensors:
            raise HfHubError(
                f"repo {repo!r} is a transformers/encoder checkpoint (safetensors), "
                "not a GGUF model. If it is a GLiNER/GLiNER2 analyzer, add it as "
                "an encoder instead (or deploy with runtime=\"encoder\")."
            )
        raise HfHubError(
            f"repo {repo!r} ships no GGUF files — pick that model's -GGUF conversion repo"
        )
    return files


def pick_gguf(files: list[HfGgufFile], quant: str | None, *, prefer: bool = False) -> HfGgufFile:
    """Choose the model GGUF for ``quant`` (or the best default available).

    ``prefer=False`` (single-repo, explicit pick from the quant chips): an
    unavailable ``quant`` is a hard error listing what IS there. ``prefer=True``
    (a batch/collection applying one quant across heterogeneous repos): the
    ``quant`` is a PREFERENCE — if a repo lacks it, fall back to the default
    quant ladder / smallest file instead of failing the whole repo.
    """
    candidates = [f for f in files if not f.is_mmproj and not f.is_multipart]
    multipart_only = [f for f in files if not f.is_mmproj and f.is_multipart]
    if not candidates:
        if multipart_only:
            raise HfHubError(
                "this repo ships only multi-part GGUFs (…-00001-of-000NN), which are "
                "not supported — pick a single-file quant or another repo"
            )
        raise HfHubError(
            "no model GGUF found in this repo — only a vision projector (mmproj) file"
        )
    if quant:
        wanted = quant.strip().upper()
        for f in candidates:
            if f.quant == wanted:
                return f
        if not prefer:
            available = sorted({f.quant or f.filename for f in candidates})
            raise HfHubError(
                f"quant {quant!r} not found; available: {', '.join(available)}"
            )
        # prefer: fall through to the default ladder below.
    for preferred in DEFAULT_QUANT_PREFERENCE:
        for f in candidates:
            if f.quant == preferred:
                return f
    # No preferred label matched (exotic naming) — smallest file is the safest
    # CPU default.
    return sorted(candidates, key=lambda f: (f.size_bytes is None, f.size_bytes or 0))[0]


def pick_mmproj(files: list[HfGgufFile]) -> HfGgufFile | None:
    """The repo's vision projector, when it ships one (largest wins on ties)."""
    mmprojs = [f for f in files if f.is_mmproj and not f.is_multipart]
    if not mmprojs:
        return None
    return sorted(mmprojs, key=lambda f: f.size_bytes or 0, reverse=True)[0]


def _known_total(files: list[HfGgufFile]) -> int | None:
    """Exact total when every required file has a Hub size."""
    if not files or any(file.size_bytes is None for file in files):
        return None
    return sum(file.size_bytes or 0 for file in files)


def _human_size(size_bytes: int) -> str:
    value = float(max(size_bytes, 0))
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "bytes" else f"{int(value)} bytes"
        value /= 1024
    return f"{size_bytes} bytes"


def _required_file(file: HfGgufFile, role: str) -> dict[str, Any]:
    return {"filename": file.filename, "role": role, "size_bytes": file.size_bytes}


def _runtime_for_family(family: str | None, *, has_gguf: bool) -> str | None:
    """Resolve the concrete local runtime implied by a family verdict."""
    if family is None:
        return "llama.cpp" if has_gguf else None
    from docie_bench.serving.model_store import FAMILIES

    contract = FAMILIES.get(family)
    if contract is None:
        return "llama.cpp" if has_gguf else None
    if contract.analyzer:
        return "encoder"
    if contract.transformers_runtime:
        return "transformers"
    if contract.multi_vector:
        return "multi_vector"
    if contract.dense_embedding:
        return "dense_embedding"
    return "llama.cpp"


def _artifact_option(
    *,
    kind: str,
    label: str,
    quant: str | None,
    files: list[tuple[HfGgufFile, str]],
    context_length: int,
    recommended: bool,
) -> dict[str, Any]:
    """One selectable artifact plan with exact download and RAM estimates."""
    from docie_bench.serving.resources import predict_footprint_bytes

    required = [file for file, _role in files]
    download_size = _known_total(required)
    model = next((file for file, role in files if role in {"model", "weights"}), None)
    projector = next((file for file, role in files if role == "vision_projector"), None)
    # A snapshot can contain several weight shards; price the complete required
    # snapshot rather than only its first safetensors file.
    model_size = (
        download_size
        if kind == "snapshot"
        else (model.size_bytes if model is not None else download_size)
    )
    mmproj_size = projector.size_bytes if projector is not None else 0
    estimate = None
    if model_size is not None and (projector is None or mmproj_size is not None):
        estimate = predict_footprint_bytes(
            model_size,
            context_length=context_length,
            mmproj_bytes=mmproj_size or 0,
        )
    return {
        "kind": kind,
        "label": label,
        "quant": quant,
        "filename": model.filename if model is not None else None,
        "required_files": [_required_file(file, role) for file, role in files],
        "download_size_bytes": download_size,
        "estimated_ram_bytes": estimate,
        "recommended": recommended,
    }


def _artifact_options(
    *,
    ggufs: list[HfGgufFile],
    snapshot_files: list[HfGgufFile],
    include_mmproj: bool,
    context_length: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Build selectable artifact plans and return the recommended quant."""
    if ggufs:
        candidates = [file for file in ggufs if not file.is_mmproj and not file.is_multipart]
        try:
            preferred = pick_gguf(ggufs, None)
        except HfHubError:
            preferred = None
        projector = pick_mmproj(ggufs) if include_mmproj else None
        options: list[dict[str, Any]] = []
        seen: set[str] = set()
        for candidate in candidates:
            # Seed requests select by quant, and pick_gguf chooses the first
            # matching file. Mirror that here so the estimate describes the
            # artifact that will actually be downloaded.
            key = candidate.quant or candidate.filename
            if key in seen:
                continue
            seen.add(key)
            files = [(candidate, "model")]
            if projector is not None:
                files.append((projector, "vision_projector"))
            options.append(
                _artifact_option(
                    kind="gguf",
                    label=candidate.quant or candidate.filename,
                    quant=candidate.quant,
                    files=files,
                    context_length=context_length,
                    recommended=candidate == preferred,
                )
            )
        return options, preferred.quant if preferred is not None else None

    if snapshot_files:
        option = _artifact_option(
            kind="snapshot",
            label="checkpoint snapshot",
            quant=None,
            files=[
                (file, "weights" if is_weights_file(file.filename) else "support")
                for file in snapshot_files
            ],
            context_length=context_length,
            recommended=True,
        )
        return [option], None
    return [], None


async def download_file(
    repo: str,
    filename: str,
    destination: Path,
    *,
    client: httpx.AsyncClient,
    revision: str = "main",
    progress: ProgressCallback | None = None,
    resume: bool = True,
) -> Path:
    """Stream one repo file to ``destination`` (``.part`` then atomic rename).

    ``progress(received_bytes, total_bytes)`` is awaited as chunks land; the
    caller owns throttling. Redirects (Hub -> CDN) are followed.

    RESUMABLE (``resume=True``): a partial ``.part`` left by a previous attempt
    (e.g. an Inngest seed step killed at its lease limit mid-2.6GB download) is
    CONTINUED via an HTTP ``Range`` request instead of restarting from zero — the
    whole reason a slow, large seed can converge across retries. The ``.part`` is
    therefore KEPT on error/cancellation (only removed on an all-or-nothing
    restart), and the caller must serialize concurrent writers to the same
    ``.part`` (see the seed's per-name lock). If the server ignores ``Range``
    (200 not 206) the download restarts cleanly; a 416 means the ``.part`` is
    already complete.

    ALREADY-COMPLETE short-circuit: if a previous attempt already FINALIZED this
    file (the canonical ``destination`` exists and no ``.part`` remains), its
    size is compared to the remote's Content-Length and, on a match, the
    download is skipped entirely. The resume path only continues a ``.part`` —
    without this, re-running a seed whose file already finished (renamed away its
    ``.part``) would restart it from byte 0 and re-fetch a multi-GB blob already
    on disk.
    """
    url = f"{HF_BASE}/{repo}/resolve/{revision}/{filename}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")

    if resume and destination.exists() and not part.exists():
        remote = await _remote_size(client, url)
        if remote is not None and destination.stat().st_size == remote:
            if progress is not None:
                await progress(remote, remote)
            return destination

    existing = part.stat().st_size if (resume and part.exists()) else 0

    headers = hf_headers()
    if existing:
        headers = {**headers, "Range": f"bytes={existing}-"}
    try:
        async with client.stream(
            "GET", url, headers=headers, follow_redirects=True, timeout=None
        ) as response:
            # Range already satisfied -> the .part holds the whole file; finalize.
            if existing and response.status_code == 416:
                part.replace(destination)
                return destination
            if response.status_code >= 400:
                raise HfHubError(
                    f"download of {filename!r} failed: HTTP {response.status_code}"
                )
            # Asked to resume but got a full 200 -> the server ignored Range;
            # start over from byte 0 (truncate) rather than appending a duplicate.
            resuming = existing > 0 and response.status_code == 206
            if existing and not resuming:
                existing = 0

            total = _content_total(response, offset=existing)
            received = existing
            mode = "ab" if resuming else "wb"
            with part.open(mode) as handle:
                async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                    handle.write(chunk)
                    received += len(chunk)
                    if progress is not None:
                        await progress(received, total)
        part.replace(destination)
        return destination
    except httpx.RequestError as exc:
        # KEEP the .part: the next attempt resumes it. Do not restart from zero.
        raise HfHubError(f"download of {filename!r} failed: {exc}") from exc


async def _remote_size(client: httpx.AsyncClient, url: str) -> int | None:
    """Content-Length of the remote file via a HEAD, or None if unavailable.

    Used only by the already-complete short-circuit: a ``None`` (HEAD failed,
    redirect target dropped the header, etc.) means "can't confirm complete", so
    the caller falls through to the normal (re)download rather than skipping.
    """
    try:
        response = await client.head(
            url, headers=hf_headers(), follow_redirects=True, timeout=30.0
        )
    except httpx.RequestError:
        return None
    if response.status_code >= 400:
        return None
    length = response.headers.get("content-length")
    return int(length) if length and length.isdigit() else None


def _content_total(response: httpx.Response, *, offset: int) -> int | None:
    """The FULL file size for the progress bar. For a 206 resume, Content-Length
    is only the remaining bytes, so prefer Content-Range's ``.../<total>``."""
    content_range = response.headers.get("content-range")
    if content_range and "/" in content_range:
        tail = content_range.rsplit("/", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    length = response.headers.get("content-length")
    if length and length.isdigit():
        return offset + int(length) if offset else int(length)
    return None


# Snapshot download (analyzer/encoder checkpoints — weights + configs).
# Hardware-specific exports are always skipped. Alternate WEIGHT formats are
# skipped too when the repo ships safetensors, since pulling .bin as well
# doubles the download for nothing — but a repo that ships only PyTorch weights
# (GLiFormer describes its own with gliner_config.json and ships
# pytorch_model.bin) is still a servable checkpoint, so they are kept then.
_ALT_WEIGHT_SUFFIXES = frozenset({".bin", ".pt", ".pth"})
_SNAPSHOT_SKIP_SUFFIXES = frozenset(
    {".gguf", ".h5", ".msgpack", ".tflite", ".ot", ".onnx"} | _ALT_WEIGHT_SUFFIXES
)
_SNAPSHOT_SKIP_DIRS = ("onnx/", "openvino/", "coreml/", "tflite/")


def _is_snapshot_file(filename: str, *, keep_alt_weights: bool = False) -> bool:
    lower = filename.lower()
    if any(lower.startswith(prefix) or f"/{prefix}" in lower for prefix in _SNAPSHOT_SKIP_DIRS):
        return False
    suffix = filename[filename.rfind(".") :].lower() if "." in filename else ""
    skip = _SNAPSHOT_SKIP_SUFFIXES
    if keep_alt_weights:
        skip = skip - _ALT_WEIGHT_SUFFIXES
    return suffix not in skip


def has_weights(files: list[HfGgufFile]) -> bool:
    """Does this file list carry loadable weights in any supported format?"""
    return any(
        file.filename.lower().endswith((".safetensors", *_ALT_WEIGHT_SUFFIXES))
        for file in files
    )


def _snapshot_files_from_siblings(
    siblings: list[dict[str, Any]], *, keep_alt_weights: bool = False
) -> list[HfGgufFile]:
    """Snapshot files from an already-fetched model-info response."""
    files: list[HfGgufFile] = []
    for sibling in siblings:
        filename = str(sibling.get("rfilename") or "")
        if not filename or not _is_snapshot_file(filename, keep_alt_weights=keep_alt_weights):
            continue
        size = sibling.get("size")
        files.append(
            HfGgufFile(
                filename=filename,
                size_bytes=int(size) if isinstance(size, (int, float)) else None,
                quant=None,
                is_mmproj=False,
                is_multipart=False,
            )
        )
    return files


def is_weights_file(filename: str) -> bool:
    """Does this file carry the model's weights, in any supported format?"""
    return filename.lower().endswith((".safetensors", *_ALT_WEIGHT_SUFFIXES))


def snapshot_files_for(siblings: list[dict[str, Any]]) -> list[HfGgufFile]:
    """The checkpoint files to fetch, safetensors preferred.

    The single answer to "which files is this snapshot?", used by both the
    deploy form and the download. They disagreed before: the download learned to
    keep PyTorch weights and the form did not, so a PyTorch-only checkpoint was
    offered with its weights missing from the list and its size short by the
    weight file.
    """
    files = _snapshot_files_from_siblings(siblings)
    if any(file.filename.lower().endswith(".safetensors") for file in files):
        return files
    return _snapshot_files_from_siblings(siblings, keep_alt_weights=True)


async def list_snapshot_files(repo: str, *, client: httpx.AsyncClient) -> list[HfGgufFile]:
    """The repo's checkpoint files (weights + config + tokenizer).

    Reuses the same ``?blobs=true`` metadata as :func:`list_repo_ggufs` but keeps
    the transformers snapshot instead of the GGUFs — for analyzer/encoder
    families served by the encoder runtime. Safetensors are preferred; a repo
    that ships only PyTorch weights keeps those instead. Refuses a repo with no
    loadable weights at all (a GGUF-only or an incompatible repo).
    """
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise HfHubError(f"invalid Hugging Face repo id {repo!r} (expected owner/name)")
    url = f"{HF_BASE}/api/models/{repo}?blobs=true"
    try:
        response = await client.get(url, headers=hf_headers(), timeout=20.0)
    except httpx.RequestError as exc:
        raise HfHubError(f"Hugging Face Hub is unreachable: {exc}") from exc
    if response.status_code == 404:
        raise HfHubError(f"repo {repo!r} does not exist on the Hugging Face Hub")
    if response.status_code in (401, 403):
        raise HfHubError(
            f"repo {repo!r} was refused by the Hub — check the id or set HF_TOKEN"
        )
    if response.status_code >= 400:
        raise HfHubError(f"Hub returned HTTP {response.status_code} for {repo!r}")
    payload = response.json()
    siblings = [s for s in payload.get("siblings", []) if isinstance(s, dict)]
    files = snapshot_files_for(siblings)
    if not has_weights(files):
        raise HfHubError(
            f"repo {repo!r} ships no safetensors or PyTorch weights — "
            "not an encoder checkpoint"
        )
    return files


async def download_snapshot(
    repo: str,
    files: list[HfGgufFile],
    destination: Path,
    *,
    client: httpx.AsyncClient,
    revision: str = "main",
    progress: ProgressCallback | None = None,
) -> Path:
    """Download every snapshot file under ``destination`` (preserving repo paths).

    ``progress(received, total)`` reports CUMULATIVE bytes across all files
    against the snapshot's known total, so a single bar tracks the whole pull.
    """
    total = sum(f.size_bytes or 0 for f in files) or None
    done_before = 0
    for file in files:
        target = destination / file.filename
        if progress is not None:
            base = done_before

            async def file_progress(received: int, _t: int | None, _base: int = base) -> None:
                await progress(_base + received, total)  # type: ignore[misc]

            await download_file(
                repo,
                file.filename,
                target,
                client=client,
                revision=revision,
                progress=file_progress,
            )
        else:
            await download_file(repo, file.filename, target, client=client, revision=revision)
        done_before += file.size_bytes or 0
    return destination


# Studio sort keys -> the Hub's `sort` field. "trending" is the discovery
# default a catalog wants; the Hub calls it `trendingScore`.
_SORT_FIELDS: dict[str, str] = {
    "trending": "trendingScore",
    "downloads": "downloads",
    "likes": "likes",
    "recent": "createdAt",
}
# Model-info fields requested inline on the LIST so a card can be family-resolved
# and roughly sized WITHOUT a per-repo round-trip (the old flow was 1 search + N
# inspect_repo calls). `config`/`gguf` carry the architecture; `safetensors`
# carries the parameter count.
_CATALOG_EXPAND: tuple[str, ...] = (
    "config",
    "gguf",
    "safetensors",
    "downloads",
    "downloadsAllTime",
    "likes",
    "trendingScore",
    "tags",
    "pipeline_tag",
    "library_name",
    "createdAt",
    "lastModified",
    "gated",
    "cardData",
)


async def search_models(
    query: str,
    *,
    client: httpx.AsyncClient,
    limit: int = 25,
    gguf_only: bool = True,
    sort: str = "downloads",
    pipeline_tag: str | None = None,
    author: str | None = None,
    library: str | None = None,
    num_parameters: str | None = None,
) -> list[dict[str, Any]]:
    """Search the Hub for models (server-side proxy, HF_TOKEN aware).

    Enriched, catalog-oriented cards. ``query`` may be empty — an empty query
    with ``sort="trending"`` (or ``recent``/``likes``) returns a discovery feed
    (top trending / newest / most-liked). ``pipeline_tag``/``author``/``library``
    are Hub-side facets. ``num_parameters`` uses the Hub's native range syntax
    (for example ``min:1B,max:3B``), so filtering happens before ``limit`` is
    applied. ``expand[]`` pulls each card's architecture + parameter count
    inline, so every card carries a PRELIMINARY support verdict
    (``resolve_family``) without a per-repo fetch — ``/hf/inspect`` remains the
    authoritative check (it also reads the projector, which the list omits).
    """
    from docie_bench.serving.arch_registry import VISION_ARCHS, resolve_family

    params: list[tuple[str, str]] = [
        ("limit", str(max(1, min(limit, 50)))),
        ("sort", _SORT_FIELDS.get(sort, "downloads")),
        ("direction", "-1"),
    ]
    if query:
        params.append(("search", query))
    if gguf_only:
        params.append(("filter", "gguf"))
    if pipeline_tag:
        params.append(("pipeline_tag", pipeline_tag))
    if author:
        params.append(("author", author))
    if library:
        params.append(("library", library))
    if num_parameters:
        params.append(("num_parameters", num_parameters))
    params.extend(("expand[]", field) for field in _CATALOG_EXPAND)

    try:
        response = await client.get(
            f"{HF_BASE}/api/models", params=params, headers=hf_headers(), timeout=20.0
        )
    except httpx.RequestError as exc:
        raise HfHubError(f"Hugging Face Hub is unreachable: {exc}") from exc
    if response.status_code >= 400:
        raise HfHubError(f"Hub search returned HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, list):
        return []

    cards: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        repo_id = item.get("id") or item.get("modelId")  # HF uses either
        if not repo_id:
            continue
        tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
        pipe = item.get("pipeline_tag")
        architecture = _extract_architecture(item)
        has_gguf = bool(item.get("gguf")) or "gguf" in tags
        has_safetensors = bool(item.get("safetensors")) or "safetensors" in tags
        # The list can't see the projector file; approximate for the PRELIM
        # verdict so a vision repo isn't wrongly flagged "needs mmproj" here.
        # inspect_repo reads the real file list and corrects it on select.
        has_mmproj = (
            (architecture or "").lower() in VISION_ARCHS
            or pipe == "image-text-to-text"
            or "image-text-to-text" in tags
        )
        card_data = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
        verdict = resolve_family(
            architecture,
            has_gguf=has_gguf,
            has_safetensors=has_safetensors,
            has_mmproj=has_mmproj,
            repo_id=str(repo_id),
            tags=tuple(tags),
            pipeline_tag=str(pipe) if pipe else None,
            base_model=_extract_base_model(card_data),
            library_name=str(item["library_name"]) if item.get("library_name") else None,
            architectures=_extract_architectures(item),
        )
        params_count = _param_count(item.get("safetensors"))
        cards.append(
            {
                "id": str(repo_id),
                "downloads": item.get("downloads"),
                "downloads_all_time": item.get("downloadsAllTime"),
                "likes": item.get("likes"),
                "trending_score": item.get("trendingScore"),
                "gated": bool(item.get("gated")),
                "tags": tags[:12],
                "pipeline_tag": str(pipe) if pipe else None,
                "library_name": item.get("library_name"),
                "created_at": item.get("createdAt"),
                "last_modified": item.get("lastModified"),
                "license": (card_data or {}).get("license") or item.get("license"),
                "architecture": architecture,
                "params": params_count,
                "param_label": _param_label(params_count),
                "size_est_bytes": _size_est_bytes(params_count, has_gguf=has_gguf),
                "verdict": verdict.verdict,
                "family": verdict.family,
                "reason": verdict.reason,
                "runtime_note": verdict.runtime_note,
                # The list omits the projector file, so this verdict is a fast
                # pre-check; the Studio confirms via /hf/inspect before download.
                "prelim": True,
            }
        )
    return cards


def _param_count(safetensors: Any) -> int | None:
    """Parameter count from the Hub's ``safetensors`` block, or None.

    Prefers ``total``; else sums the per-dtype ``parameters`` map. GGUF-only
    repos usually omit this block, so a null count is normal (the card shows a
    dash and falls back to the size hint in the repo name)."""
    if not isinstance(safetensors, dict):
        return None
    total = safetensors.get("total")
    if isinstance(total, int) and total > 0:
        return total
    parameters = safetensors.get("parameters")
    if isinstance(parameters, dict):
        summed = sum(v for v in parameters.values() if isinstance(v, int))
        return summed or None
    return None


def _param_label(params: int | None) -> str | None:
    """Human parameter label: 1_500_000_000 -> "1.5B", 137_000_000 -> "137M"."""
    if not params or params <= 0:
        return None
    if params >= 1_000_000_000:
        return f"{params / 1_000_000_000:.1f}".rstrip("0").rstrip(".") + "B"
    if params >= 1_000_000:
        return f"{round(params / 1_000_000)}M"
    return f"{round(params / 1_000)}K"


def _size_est_bytes(params: int | None, *, has_gguf: bool) -> int | None:
    """Rough on-disk/RAM estimate from the parameter count, or None when unknown.

    A GGUF Q4 lands near ~0.6 bytes/param (4-bit weights + KV/overhead); an
    unquantized safetensors checkpoint is ~2 bytes/param (bf16). Deliberately
    coarse — enough to badge "fits this node" at browse time, not a promise."""
    if not params or params <= 0:
        return None
    return int(params * (0.6 if has_gguf else 2.0))


_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
# The metadata block of a large-vocabulary GGUF is a few MB; past this the
# file is not one we can classify cheaply.
_GGUF_HEADER_CAP = 64 * 1024 * 1024


class _HeaderReader:
    def __init__(self, chunks: Any) -> None:
        self._chunks = chunks
        self._buf = bytearray()
        self._consumed = 0

    async def take(self, n: int) -> bytes:
        while len(self._buf) < n:
            if self._consumed > _GGUF_HEADER_CAP:
                raise HfHubError("GGUF metadata exceeds the header read cap")
            chunk = await self._chunks.__anext__()
            self._consumed += len(chunk)
            self._buf += chunk
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    async def u32(self) -> int:
        return int.from_bytes(await self.take(4), "little")

    async def u64(self) -> int:
        return int.from_bytes(await self.take(8), "little")

    async def string(self) -> str:
        return (await self.take(await self.u64())).decode("utf-8", "replace")

    async def skip_value(self, value_type: int) -> None:
        if value_type == _GGUF_STRING:
            await self.take(await self.u64())
        elif value_type == _GGUF_ARRAY:
            element_type = await self.u32()
            for _ in range(await self.u64()):
                await self.skip_value(element_type)
        elif value_type in _GGUF_SCALAR_SIZES:
            await self.take(_GGUF_SCALAR_SIZES[value_type])
        else:
            raise HfHubError(f"unknown GGUF metadata type {value_type}")


def _decision_header_candidate(
    ggufs: list[HfGgufFile], architecture: str | None, tags: list[str], pipeline_tag: Any
) -> HfGgufFile | None:
    """The GGUF whose header settles "decision model or not", when the Hub
    metadata hints at one. Every quant of a repo shares its metadata, so the
    smallest single file is read."""
    from docie_bench.serving.arch_registry import (
        CLASSIFICATION_PIPELINES,
        DECISION_HUB_TAG,
    )

    hinted = DECISION_HUB_TAG in {t.strip().lower() for t in tags} or (
        pipeline_tag in CLASSIFICATION_PIPELINES
    )
    if not hinted:
        return None
    # imatrix GGUFs hold calibration data, not a model.
    candidates = [
        g
        for g in ggufs
        if not g.is_mmproj and not g.is_multipart and "imatrix" not in g.filename.lower()
    ]
    if not candidates:
        return None
    # A repo can ship a chat build beside a "-decision" build.
    return min(
        candidates,
        key=lambda g: (
            "decision" not in g.filename.lower(),
            g.size_bytes is None,
            g.size_bytes or 0,
        ),
    )


async def read_gguf_decision_type(
    repo: str, filename: str, *, client: httpx.AsyncClient, revision: str = "main"
) -> str | None:
    """The ``{arch}.decision.type`` of a GGUF on the Hub, or None if it has none.

    Streams only the metadata block, never the tensors. This is the signal
    llama-server itself uses to switch into decision mode (ggml-org/llama.cpp
    #29818); the ``decision-model`` Hub tag is not, and many chat fine-tunes
    carry it.
    """
    url = f"{HF_BASE}/{repo}/resolve/{revision}/{filename}"
    try:
        async with client.stream(
            "GET", url, headers=hf_headers(), follow_redirects=True, timeout=30.0
        ) as response:
            if response.status_code >= 400:
                raise HfHubError(f"Hub returned HTTP {response.status_code} for {filename!r}")
            reader = _HeaderReader(response.aiter_bytes(1 << 16))
            if await reader.take(4) != b"GGUF":
                raise HfHubError(f"{filename!r} is not a GGUF file")
            await reader.take(4)  # version
            await reader.u64()  # tensor count
            for _ in range(await reader.u64()):
                key = await reader.string()
                value_type = await reader.u32()
                if key.endswith(".decision.type") and value_type == _GGUF_STRING:
                    return await reader.string()
                await reader.skip_value(value_type)
    except (httpx.RequestError, StopAsyncIteration) as exc:
        raise HfHubError(f"could not read the GGUF header of {filename!r}: {exc}") from exc
    return None


async def inspect_repo(
    repo: str,
    *,
    client: httpx.AsyncClient,
    context_length: int = DEFAULT_DEPLOY_CONTEXT_LENGTH,
    node_available_bytes: int | None = None,
) -> dict[str, Any]:
    """Pre-flight support detection for a repo — WITHOUT downloading weights.

    Reads the architecture from the Hub's parsed metadata (the ``gguf`` block
    for GGUF repos: ``general.architecture`` + chat template; else the model
    ``config``'s ``model_type``/``architectures``; else the raw ``config.json``),
    detects modality signals (GGUF / safetensors / mmproj), and resolves them to
    a family + a verdict via :mod:`docie_bench.serving.arch_registry`.

    In addition to the architecture verdict, the response is an actionable
    deployment preflight: concrete runtime, required files, recommended quant,
    exact known download size, predicted RAM at ``context_length``, live-node
    fit, blockers, warnings, and operator recommendations.
    """
    from docie_bench.serving.arch_registry import resolve_family

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise HfHubError(f"invalid Hugging Face repo id {repo!r} (expected owner/name)")
    url = f"{HF_BASE}/api/models/{repo}?blobs=true"
    try:
        response = await client.get(url, headers=hf_headers(), timeout=20.0)
    except httpx.RequestError as exc:
        raise HfHubError(f"Hugging Face Hub is unreachable: {exc}") from exc
    if response.status_code == 404:
        raise HfHubError(f"repo {repo!r} does not exist on the Hugging Face Hub")
    if response.status_code in (401, 403):
        raise HfHubError(f"repo {repo!r} was refused by the Hub — check the id or set HF_TOKEN")
    if response.status_code >= 400:
        raise HfHubError(f"Hub returned HTTP {response.status_code} for {repo!r}")
    payload = response.json()

    siblings = [s for s in payload.get("siblings", []) if isinstance(s, dict)]
    ggufs = [g for s in siblings if (g := _gguf_from_sibling(s)) is not None]
    has_gguf = bool(ggufs)
    has_safetensors = any(
        str(s.get("rfilename", "")).endswith(".safetensors") for s in siblings
    )
    has_mmproj = any(g.is_mmproj for g in ggufs)

    architecture = _extract_architecture(payload)
    architectures = _extract_architectures(payload)
    # Custom-code detection: a safetensors checkpoint with an `auto_map` (or an
    # explicit `trust_remote_code`) in its config executes the repo's own Python
    # on the serving node. Only relevant to the transformers last resort (a GGUF
    # is served by llama.cpp, which never runs repo code), so we read the config
    # only for safetensors-only repos — reusing the same fetch as the arch
    # fallback to avoid a second round-trip.
    needs_trust_remote_code = False
    if has_safetensors and (architecture is None or not has_gguf):
        config_arch, cfg_trust, config_archs = await _config_details(repo, client)
        if architecture is None:
            architecture = config_arch
        if not architectures:
            architectures = config_archs
        # Trust only matters for the transformers path (no GGUF); a GGUF is
        # served by llama.cpp, which never imports repo code.
        if not has_gguf:
            needs_trust_remote_code = cfg_trust

    tags = [str(t) for t in (payload.get("tags") or []) if isinstance(t, str)]
    pipe = payload.get("pipeline_tag")
    card_data = payload.get("cardData") if isinstance(payload.get("cardData"), dict) else {}
    decision_type: str | None = None
    decision_header_read = False
    header_file = _decision_header_candidate(ggufs, architecture, tags, pipe)
    if header_file is not None:
        try:
            decision_type = await read_gguf_decision_type(
                repo,
                header_file.filename,
                client=client,
                revision=str(payload.get("sha") or "main"),
            )
            decision_header_read = True
        except HfHubError:
            logger.warning("decision header unreadable for %s/%s", repo, header_file.filename)
    result = resolve_family(
        architecture,
        has_gguf=has_gguf,
        has_safetensors=has_safetensors,
        has_mmproj=has_mmproj,
        repo_id=repo,
        tags=tuple(tags),
        pipeline_tag=str(pipe) if pipe else None,
        base_model=_extract_base_model(card_data),
        library_name=str(payload["library_name"]) if payload.get("library_name") else None,
        gguf_decision_type=decision_type,
        gguf_header_read=decision_header_read,
        architectures=architectures,
    )
    from docie_bench.serving.model_store import FAMILIES

    suggested_contract = FAMILIES.get(result.family or "")
    # A family that always launches with --trust-remote-code needs the approval
    # even when config.json (and its auto_map) could not be read.
    if suggested_contract is not None and suggested_contract.trust_remote_code:
        needs_trust_remote_code = True
    snapshot_files = snapshot_files_for(siblings) if not has_gguf else []
    from docie_bench.serving.model_store import FAMILIES

    contract = FAMILIES.get(result.family or "")
    options, recommended_quant = _artifact_options(
        ggufs=ggufs,
        snapshot_files=snapshot_files,
        include_mmproj=bool(contract and contract.needs_mmproj),
        context_length=context_length,
    )
    for option in options:
        estimate = option["estimated_ram_bytes"]
        option["node_available_bytes"] = node_available_bytes
        option["fits_node"] = (
            estimate <= node_available_bytes
            if isinstance(estimate, int) and isinstance(node_available_bytes, int)
            else None
        )
    selected = next((option for option in options if option["recommended"]), None)
    if selected is None and options:
        selected = options[0]

    blockers: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    recommendations: list[str] = []
    if result.verdict == "unsupported":
        blockers.append({"code": "unsupported", "message": result.reason})
    elif result.verdict == "needs_family":
        # A missing projector/GGUF is not answered by picking a family.
        code = "artifact_missing" if result.missing_artifact else "family_required"
        blockers.append({"code": code, "message": result.reason})
    if not options:
        multipart = any(file.is_multipart and not file.is_mmproj for file in ggufs)
        message = (
            "Only multipart GGUF artifacts are available; this store currently requires "
            "a single-file GGUF."
            if multipart
            else "No downloadable serving artifact could be selected from this repository."
        )
        blockers.append({"code": "no_servable_artifact", "message": message})
    if selected is not None:
        if selected["estimated_ram_bytes"] is None:
            warnings.append(
                {
                    "code": "ram_unknown",
                    "message": (
                        "One or more required file sizes are unavailable, so RAM "
                        "cannot be estimated."
                    ),
                }
            )
        elif node_available_bytes is None:
            warnings.append(
                {
                    "code": "capacity_unknown",
                    "message": (
                        "No live serving-node capacity snapshot is available; fit is unknown."
                    ),
                }
            )
        elif selected["fits_node"] is False:
            deficit = selected["estimated_ram_bytes"] - node_available_bytes
            blockers.append(
                {
                    "code": "insufficient_memory",
                    "message": (
                        f"The recommended artifact needs about {_human_size(deficit)} more than "
                        "the current deployable RAM budget."
                    ),
                }
            )
    if result.runtime_note:
        warnings.append({"code": "runtime_caveat", "message": result.runtime_note})
    runtime = _runtime_for_family(result.family, has_gguf=has_gguf)
    if runtime == "transformers":
        recommendations.append(
            "Prefer a GGUF conversion of this model when available; it generally "
            "uses much less RAM on CPU."
        )
    if needs_trust_remote_code:
        blockers.append(
            {
                "code": "remote_code_approval_required",
                "message": (
                    "This checkpoint requires executing repository Python code on the serving node."
                ),
            }
        )
        trusted_family = (
            result.family
            if suggested_contract is not None and suggested_contract.trust_remote_code
            else "transformers_trust_remote_code"
        )
        recommendations.append(
            f"Review the repository code; seed it with the {trusted_family} family and "
            "approve the code only if you trust it."
        )
    if recommended_quant:
        recommendations.append(
            f"{recommended_quant} is the preferred available CPU quantization for the "
            "initial deployment."
        )
    fitting_alternatives = [
        option for option in options if option is not selected and option.get("fits_node") is True
    ]
    if selected is not None and selected.get("fits_node") is False and fitting_alternatives:
        labels = ", ".join(str(option["label"]) for option in fitting_alternatives[:3])
        recommendations.append(f"Choose a smaller artifact that fits this node: {labels}.")

    readiness = "blocked" if blockers else "caution" if warnings else "ready"
    return {
        "repo": repo,
        "revision": payload.get("sha"),
        "architecture": architecture,
        "verdict": result.verdict,
        "readiness": readiness,
        "family": result.family,
        "runtime": runtime,
        "reason": result.reason,
        "runtime_note": result.runtime_note,
        "has_gguf": has_gguf,
        "has_safetensors": has_safetensors,
        "has_mmproj": has_mmproj,
        # True only for the transformers last resort when the checkpoint runs
        # custom repo code — the Studio surfaces a security note and the
        # transformers_trust_remote_code family.
        "needs_trust_remote_code": needs_trust_remote_code,
        "quants": sorted(
            {g.quant for g in ggufs if g.quant and not g.is_mmproj and not g.is_multipart}
        ),
        "recommended_quant": recommended_quant,
        "context_length": context_length,
        "node_available_bytes": node_available_bytes,
        "fits_node": selected.get("fits_node") if selected is not None else None,
        "download_size_bytes": (
            selected.get("download_size_bytes") if selected is not None else None
        ),
        "estimated_ram_bytes": (
            selected.get("estimated_ram_bytes") if selected is not None else None
        ),
        "required_files": selected.get("required_files", []) if selected is not None else [],
        "artifact_options": options,
        "blockers": blockers,
        "warnings": warnings,
        "recommendations": recommendations,
        "suggested_name": default_store_name(repo),
    }


def _extract_architecture(payload: dict[str, Any]) -> str | None:
    """Architecture from the Hub model-info payload (gguf block, then config)."""
    gguf = payload.get("gguf")
    if isinstance(gguf, dict) and gguf.get("architecture"):
        return str(gguf["architecture"])
    config = payload.get("config")
    if isinstance(config, dict):
        if config.get("model_type"):
            return str(config["model_type"])
        archs = config.get("architectures")
        if isinstance(archs, list) and archs:
            return str(archs[0])
    return None


def _extract_architectures(payload: dict[str, Any]) -> tuple[str, ...]:
    """The config's ``architectures`` list (the model head, e.g.
    ``DebertaV2ForSequenceClassification``), empty when the Hub has none."""
    config = payload.get("config")
    archs = config.get("architectures") if isinstance(config, dict) else None
    if not isinstance(archs, list):
        return ()
    return tuple(str(a) for a in archs if isinstance(a, str))


def _extract_base_model(card_data: dict[str, Any] | None) -> str | None:
    """The Hub model card's ``base_model`` provenance field, if recorded.

    Finetune/quant lineage (e.g. a GGUF requant of ``numind/NuExtract-3.0``)
    -- feeds ``resolve_family``'s "confirmed" tier, which survives a repo
    rename that would defeat a name-substring check. The field is either a
    single repo id string or a list of them (multi-base merges); only the
    first is used, since ``resolve_family`` only checks for one lineage.
    """
    if not isinstance(card_data, dict):
        return None
    base_model = card_data.get("base_model")
    if isinstance(base_model, str):
        return base_model
    if isinstance(base_model, list) and base_model and isinstance(base_model[0], str):
        return base_model[0]
    return None


async def _config_details(
    repo: str, client: httpx.AsyncClient
) -> tuple[str | None, bool, tuple[str, ...]]:
    """Read ``(architecture, needs_trust_remote_code, architectures)`` from the
    raw config.json.

    ``architecture`` falls back to ``model_type``/``architectures[0]``.
    ``needs_trust_remote_code`` is True when the config carries an ``auto_map``
    (custom modeling code the loader must import) or an explicit
    ``trust_remote_code`` flag — either means loading executes the repo's own
    Python on the serving node. Best-effort: any fetch/parse failure returns
    ``(None, False, ())``.
    """
    url = f"{HF_BASE}/{repo}/resolve/main/config.json"
    try:
        response = await client.get(
            url, headers=hf_headers(), follow_redirects=True, timeout=15.0
        )
    except httpx.RequestError:
        return None, False, ()
    if response.status_code >= 400:
        return None, False, ()
    try:
        config = response.json()
    except ValueError:
        return None, False, ()
    if not isinstance(config, dict):
        return None, False, ()
    architecture: str | None = None
    if config.get("model_type"):
        architecture = str(config["model_type"])
    else:
        archs = config.get("architectures")
        if isinstance(archs, list) and archs:
            architecture = str(archs[0])
    needs_trust = bool(config.get("auto_map")) or bool(config.get("trust_remote_code"))
    return architecture, needs_trust, _extract_architectures({"config": config})


async def list_collection(slug: str, *, client: httpx.AsyncClient) -> dict[str, Any]:
    """A HF collection's model repos (``owner/slug-hash`` or its full URL).

    Returns ``{"slug", "title", "models": [repo ids]}`` in the collection's
    curated order — the provider's own grouping, which is exactly the nesting
    the Studio's collection picker surfaces.
    """
    cleaned = slug.strip()
    if cleaned.startswith("http"):
        cleaned = cleaned.split("/collections/", 1)[-1]
    cleaned = cleaned.strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", cleaned):
        raise HfHubError(
            f"invalid collection {slug!r} (expected owner/slug-hash or its URL)"
        )
    url = f"{HF_BASE}/api/collections/{cleaned}"
    try:
        response = await client.get(url, headers=hf_headers(), timeout=20.0)
    except httpx.RequestError as exc:
        raise HfHubError(f"Hugging Face Hub is unreachable: {exc}") from exc
    if response.status_code == 404:
        raise HfHubError(f"collection {cleaned!r} does not exist")
    if response.status_code >= 400:
        raise HfHubError(f"Hub returned HTTP {response.status_code} for {cleaned!r}")
    payload = response.json()
    models = [
        str(item.get("id"))
        for item in payload.get("items", [])
        if isinstance(item, dict) and item.get("type") == "model" and item.get("id")
    ]
    return {"slug": cleaned, "title": payload.get("title") or cleaned, "models": models}
