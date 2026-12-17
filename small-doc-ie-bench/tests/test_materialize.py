"""Filling a node's store from the shared repository (#595 stage 2c)."""

from __future__ import annotations

import threading
from collections import namedtuple
from pathlib import Path

import pytest

from docie_bench.serving import materialize as mat
from docie_bench.serving.materialize import MaterializeError, materialize
from docie_bench.serving.model_repository import LocalObjectStore, ModelRepository
from docie_bench.serving.model_store import ModelStore

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def repo(tmp_path: Path) -> ModelRepository:
    return ModelRepository(LocalObjectStore(tmp_path / "bucket"))


def _publish_gguf(repo: ModelRepository, tmp_path: Path, name: str = "nuextract3") -> str:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "model.gguf").write_bytes(b"GGUF" + b"w" * 4096)
    (src / "mmproj.gguf").write_bytes(b"GGUF" + b"p" * 1024)
    result = repo.publish(
        name=name,
        family="nuextract3",
        kind="gguf",
        files=[
            ("model", "model.gguf", src / "model.gguf"),
            ("mmproj", "mmproj.gguf", src / "mmproj.gguf"),
        ],
    )
    return result.manifest_digest


def test_a_published_gguf_lands_in_a_fresh_store(repo, tmp_path: Path) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")

    result = materialize(repo, store, "nuextract3", digest)

    entry = store.entry("nuextract3")
    assert entry.family == "nuextract3"
    assert Path(entry.model_path).read_bytes() == (tmp_path / "src" / "model.gguf").read_bytes()
    assert entry.mmproj_path is not None
    assert sorted(result["fetched"]) == ["mmproj.gguf", "model.gguf"]
    assert not list((tmp_path / "node").glob(".materialize-*"))
    # Already there: nothing fetched the second time.
    assert materialize(repo, store, "nuextract3", digest)["already_present"] is True


def test_a_published_snapshot_lands_as_a_directory(repo, tmp_path: Path) -> None:
    src = tmp_path / "snap"
    (src / "sub").mkdir(parents=True)
    (src / "model.safetensors").write_bytes(b"w" * 2048)
    (src / "sub" / "tokenizer.json").write_text("{}")
    digest = repo.publish(
        name="gliner-small",
        family="encoder_gliner",
        kind="snapshot",
        files=[
            ("snapshot", "model.safetensors", src / "model.safetensors"),
            ("snapshot", "sub/tokenizer.json", src / "sub" / "tokenizer.json"),
        ],
    ).manifest_digest
    store = ModelStore(tmp_path / "node")

    materialize(repo, store, "gliner-small", digest)

    root = Path(store.entry("gliner-small").model_path)
    assert (root / "sub" / "tokenizer.json").read_text() == "{}"


def test_not_enough_disk_is_refused_before_any_download(repo, tmp_path: Path, monkeypatch) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    monkeypatch.setattr(mat.shutil, "disk_usage", lambda _p: Usage(0, 0, 100))
    fetched: list[str] = []
    monkeypatch.setattr(repo, "fetch_blob", lambda entry, dest: fetched.append(entry.path))

    with pytest.raises(MaterializeError, match="not enough disk"):
        materialize(repo, store, "nuextract3", digest)

    assert fetched == []
    assert store.list() == []


def test_a_corrupt_blob_registers_nothing(repo, tmp_path: Path) -> None:
    digest = _publish_gguf(repo, tmp_path)
    blobs = tmp_path / "bucket" / "blobs"
    for blob in blobs.rglob("*"):
        if blob.is_file() and blob.stat().st_size > 2000:
            blob.write_bytes(b"GGUF" + b"x" * 4096)
    store = ModelStore(tmp_path / "node")

    with pytest.raises(MaterializeError, match="integrity"):
        materialize(repo, store, "nuextract3", digest)

    assert store.list() == []


def test_an_interrupted_pull_resumes_with_what_is_missing(
    repo, tmp_path: Path, monkeypatch
) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    real = repo.fetch_blob
    calls: list[str] = []

    def flaky(entry, dest):
        calls.append(entry.path)
        if entry.path == "mmproj.gguf" and calls.count("mmproj.gguf") == 1:
            raise ConnectionError("bucket went away")
        real(entry, dest)

    monkeypatch.setattr(repo, "fetch_blob", flaky)
    with pytest.raises(ConnectionError):
        materialize(repo, store, "nuextract3", digest)
    assert store.list() == []

    result = materialize(repo, store, "nuextract3", digest)

    assert result["fetched"] == ["mmproj.gguf"]
    assert calls.count("model.gguf") == 1
    assert store.entry("nuextract3").mmproj_path is not None


def test_concurrent_pulls_of_one_model_transfer_once(repo, tmp_path: Path, monkeypatch) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    real = repo.fetch_blob
    calls: list[str] = []

    def counted(entry, dest):
        calls.append(entry.path)
        real(entry, dest)

    monkeypatch.setattr(repo, "fetch_blob", counted)
    results: list[dict] = []
    def pull() -> None:
        results.append(materialize(repo, store, "nuextract3", digest))

    threads = [threading.Thread(target=pull) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(calls) == ["mmproj.gguf", "model.gguf"]
    assert sum(not r["already_present"] for r in results) == 1


def test_reservations_count_against_other_pulls(repo, tmp_path: Path, monkeypatch) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    free = mat.HEADROOM_MARGIN_BYTES + 6000
    monkeypatch.setattr(mat.shutil, "disk_usage", lambda _p: Usage(0, 0, free))
    monkeypatch.setitem(mat._RESERVED, "another-model", (tmp_path / "other-staging", 4000))

    with pytest.raises(MaterializeError, match="not enough disk"):
        materialize(repo, store, "nuextract3", digest)

    mat._RESERVED.pop("another-model")
    assert materialize(repo, store, "nuextract3", digest)["already_present"] is False


def test_bytes_another_pull_already_wrote_are_not_counted_twice(
    repo, tmp_path: Path, monkeypatch
) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    other = tmp_path / "other-staging"
    other.mkdir()
    (other / "half.partial").write_bytes(b"x" * 3000)
    # 4000 reserved, 3000 of it already on disk (so already out of "free").
    monkeypatch.setitem(mat._RESERVED, "another-model", (other, 4000))
    monkeypatch.setattr(
        mat.shutil, "disk_usage", lambda _p: Usage(0, 0, mat.HEADROOM_MARGIN_BYTES + 6200)
    )

    assert materialize(repo, store, "nuextract3", digest)["already_present"] is False


def test_a_different_build_under_the_same_name_is_a_conflict(repo, tmp_path: Path) -> None:
    first = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    materialize(repo, store, "nuextract3", first)
    src = tmp_path / "src2"
    src.mkdir()
    (src / "model.gguf").write_bytes(b"GGUF" + b"v2" * 3000)
    second = repo.publish(
        name="nuextract3", family="nuextract3", kind="gguf",
        files=[("model", "model.gguf", src / "model.gguf"),
               ("mmproj", "mmproj.gguf", tmp_path / "src" / "mmproj.gguf")],
    ).manifest_digest
    assert second != first

    with pytest.raises(MaterializeError, match="already holds"):
        materialize(repo, store, "nuextract3", second)


def test_a_locally_seeded_model_is_not_taken_for_a_publication(repo, tmp_path: Path) -> None:
    digest = _publish_gguf(repo, tmp_path)
    store = ModelStore(tmp_path / "node")
    store.add_gguf(
        name="nuextract3", family="nuextract3", model_gguf=tmp_path / "src" / "model.gguf",
        mmproj=tmp_path / "src" / "mmproj.gguf",
    )

    with pytest.raises(MaterializeError, match="another source"):
        materialize(repo, store, "nuextract3", digest)


# --- a deploy that needs the model copies it in the background --------------


@pytest.fixture
def node(repo, tmp_path: Path, monkeypatch):
    from docie_bench.serving import model_repository

    monkeypatch.setenv("DOCIE_MODEL_STORE_DIR", str(tmp_path / "node"))
    monkeypatch.setattr(model_repository, "repository_from_settings", lambda: repo)
    mat._PULLS.clear()
    mat._PULL_ERRORS.clear()
    yield ModelStore(tmp_path / "node")
    for thread in list(mat._PULLS.values()):
        thread.join(5)


def _settle() -> None:
    for thread in list(mat._PULLS.values()):
        thread.join(5)


def test_a_missing_model_is_copied_while_the_start_waits(repo, node, tmp_path: Path) -> None:
    digest = _publish_gguf(repo, tmp_path)

    with pytest.raises(mat.ProvisioningError):
        mat.ensure_pulled("nuextract3", digest)
    _settle()

    mat.ensure_pulled("nuextract3", digest)  # present now: returns
    assert node.entry("nuextract3").mmproj_path is not None


def test_a_failed_copy_is_reported_once_then_retried(
    repo, node, tmp_path: Path, monkeypatch
) -> None:
    digest = _publish_gguf(repo, tmp_path)
    real = repo.fetch_blob
    attempts: list[int] = []

    def fails_first(entry, dest):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("bucket went away")
        real(entry, dest)

    monkeypatch.setattr(repo, "fetch_blob", fails_first)
    with pytest.raises(mat.ProvisioningError):
        mat.ensure_pulled("nuextract3", digest)
    _settle()

    with pytest.raises(MaterializeError, match="bucket went away"):
        mat.ensure_pulled("nuextract3", digest)
    with pytest.raises(mat.ProvisioningError):
        mat.ensure_pulled("nuextract3", digest)
    _settle()

    mat.ensure_pulled("nuextract3", digest)
    assert node.list()


def test_the_start_hook_copies_before_serving(repo, node, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from docie_bench.inngest.worker import _desired_state_deployer

    digest = _publish_gguf(repo, tmp_path)
    served: list[str] = []
    plane = SimpleNamespace(
        supervisor=SimpleNamespace(serve_store_model=lambda model, **kw: served.append(model))
    )
    deploy = _desired_state_deployer(plane)
    spec = {"model": "nuextract3", "pull_digest": digest}

    with pytest.raises(mat.ProvisioningError):
        deploy("nuextract3-a1b2c3", spec)
    assert served == []
    _settle()

    deploy("nuextract3-a1b2c3", spec)
    assert served == ["nuextract3"]


def test_a_start_refuses_a_different_build_already_on_the_node(repo, node, tmp_path: Path) -> None:
    first = _publish_gguf(repo, tmp_path)
    with pytest.raises(mat.ProvisioningError):
        mat.ensure_pulled("nuextract3", first)
    _settle()

    with pytest.raises(MaterializeError, match="already holds"):
        mat.ensure_pulled("nuextract3", "sha256:" + "b" * 64)
