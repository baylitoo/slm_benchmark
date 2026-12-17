"""Fill this node's model store from the shared repository (#595 stage 2c).

One pinned manifest at a time: headroom is checked before the first byte,
each file is downloaded and verified into a staging directory inside the
store root, and the store entry is registered only once every file has
arrived. A pull cut off midway leaves verified files in staging, so the next
attempt fetches only what is missing; nothing under the canonical name is
ever partial.

Blocking (network + hashing): callers run it in a thread.
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from docie_bench.serving.manifest import Manifest, digest_hex
from docie_bench.serving.model_repository import ModelRepository, ModelRepositoryError
from docie_bench.serving.model_store import ModelStore, ModelStoreError

#: Free space kept beyond the download itself, for logs, temp files and the
#: registration step.
HEADROOM_MARGIN_BYTES = 1024**3

#: Beside the entry's files, which publication this node holds under the name.
BUILD_MARKER = "publication.sha256"

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
#: Active pulls: name -> (staging directory, bytes it holds when complete).
_RESERVED: dict[str, tuple[Path, int]] = {}


class MaterializeError(RuntimeError):
    """The model could not be put on this node; the message says why."""


def _lock(name: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(name, threading.Lock())


def _written(staging: Path) -> int:
    if not staging.is_dir():
        return 0
    return sum(p.stat().st_size for p in staging.rglob("*") if p.is_file())


@contextmanager
def _reservation(name: str, root: Path, staging: Path, total: int) -> Iterator[None]:
    """Hold what a pull still has to write against the disk, so concurrent
    pulls of different models cannot each pass the check and then fill it
    together. Bytes a pull already wrote are counted once: in ``free``."""
    with _LOCKS_GUARD:
        pending = sum(max(t - _written(s), 0) for s, t in _RESERVED.values())
        free = shutil.disk_usage(root).free - pending
        needed = max(total - _written(staging), 0)
        if needed + HEADROOM_MARGIN_BYTES > free:
            raise MaterializeError(
                f"not enough disk for {name!r}: needs {needed} bytes plus a "
                f"{HEADROOM_MARGIN_BYTES}-byte margin, {max(free, 0)} free on {root}"
            )
        _RESERVED[name] = (staging, total)
    try:
        yield
    finally:
        with _LOCKS_GUARD:
            _RESERVED.pop(name, None)


def _staging(store: ModelStore, manifest: Manifest, digest: str) -> Path:
    return store.root / f".materialize-{manifest.name}-{digest_hex(digest)[:16]}"


def _present(path: Path, size: int) -> bool:
    # fetch_blob renames into place only after the digest matched, so a file
    # of the right size in staging is one this node already verified.
    return path.is_file() and path.stat().st_size == size


def _register(store: ModelStore, manifest: Manifest, staging: Path) -> None:
    if manifest.kind == "snapshot":
        store.add_snapshot(
            name=manifest.name, family=manifest.family, snapshot_dir=staging,
            source=manifest.source,
        )
        return
    model = manifest.file_for("model")
    if model is None:
        raise MaterializeError(f"manifest for {manifest.name!r} has no model file")
    mmproj = manifest.file_for("mmproj")
    store.add_gguf(
        name=manifest.name,
        family=manifest.family,
        model_gguf=staging / model.path,
        mmproj=staging / mmproj.path if mmproj else None,
        source=manifest.source,
    )


def materialize(
    repository: ModelRepository, store: ModelStore, name: str, digest: str
) -> dict[str, Any]:
    """Put publication ``digest`` of ``name`` in ``store``; idempotent."""
    with _lock(name):
        if name in {e.name for e in store.list()}:
            marker = store.root / name / BUILD_MARKER
            held = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
            if held == digest:
                return {"name": name, "manifest": digest, "fetched": [], "already_present": True}
            raise MaterializeError(
                f"this node already holds {name!r} "
                + (f"as publication {held}" if held else "from another source")
                + f", not {digest}; remove it from this node first to replace it"
            )
        try:
            manifest = repository.manifest(name, digest)
        except ModelRepositoryError as exc:
            raise MaterializeError(str(exc)) from exc
        staging = _staging(store, manifest, digest)
        missing = [f for f in manifest.files if not _present(staging / f.path, f.size_bytes)]
        needed = sum(f.size_bytes for f in missing)
        store.root.mkdir(parents=True, exist_ok=True)
        with _reservation(name, store.root, staging, sum(f.size_bytes for f in manifest.files)):
            for entry in missing:
                try:
                    repository.fetch_blob(entry, staging / entry.path)
                except ModelRepositoryError as exc:
                    raise MaterializeError(str(exc)) from exc
            try:
                _register(store, manifest, staging)
            except ModelStoreError as exc:
                raise MaterializeError(f"could not register {name!r}: {exc}") from exc
            (store.root / name / BUILD_MARKER).write_text(digest + "\n", encoding="utf-8")
        shutil.rmtree(staging, ignore_errors=True)
        return {
            "name": name,
            "manifest": digest,
            "family": manifest.family,
            "fetched": [f.path for f in missing],
            "bytes": needed,
            "already_present": False,
        }


__all__ = ["HEADROOM_MARGIN_BYTES", "MaterializeError", "materialize"]
