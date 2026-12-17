"""Central publishes what it downloads to the shared repository (#595)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from docie_bench.serving import model_repository as mr
from docie_bench.serving.materialize import materialize
from docie_bench.serving.model_repository import LocalObjectStore, ModelRepository
from docie_bench.serving.model_store import ModelStore


@pytest.fixture
def downloaded(tmp_path: Path) -> ModelStore:
    """A store holding lfm2.5-350m, as a finished download leaves it."""
    origin = ModelRepository(LocalObjectStore(tmp_path / "origin"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "model.gguf").write_bytes(b"GGUF" + b"w" * 4096)
    result = origin.publish(
        name="lfm2.5-350m",
        family="openai_chat",
        kind="gguf",
        files=[("model", "model.gguf", src / "model.gguf")],
    )
    store = ModelStore(tmp_path / "central")
    materialize(origin, store, "lfm2.5-350m", result.manifest_digest)
    return store


def _configure(monkeypatch, *, enabled: bool, repository: object) -> None:
    monkeypatch.setattr(
        "docie_bench.settings.get_settings",
        lambda: SimpleNamespace(model_store_auto_publish=enabled),
    )
    monkeypatch.setattr(mr, "repository_from_settings", lambda: repository)


def test_central_publishes_a_download(downloaded, monkeypatch, tmp_path: Path) -> None:
    shared = ModelRepository(LocalObjectStore(tmp_path / "shared"))
    _configure(monkeypatch, enabled=True, repository=shared)

    outcome = mr.auto_publish(downloaded, "lfm2.5-350m")

    assert outcome is not None
    assert "error" not in outcome
    assert shared.resolve("lfm2.5-350m") == outcome["manifest"]


def test_off_by_default_so_read_only_nodes_never_try(
    downloaded, monkeypatch, tmp_path: Path
) -> None:
    shared = ModelRepository(LocalObjectStore(tmp_path / "shared"))
    _configure(monkeypatch, enabled=False, repository=shared)

    assert mr.auto_publish(downloaded, "lfm2.5-350m") is None
    assert not (tmp_path / "shared").exists()


def test_a_failed_publication_is_reported_not_raised(downloaded, monkeypatch) -> None:
    class Denied:
        def publish(self, **_: object) -> None:
            raise mr.ModelRepositoryError("access denied for blobs/…")

    _configure(monkeypatch, enabled=True, repository=Denied())

    outcome = mr.auto_publish(downloaded, "lfm2.5-350m")

    assert outcome == {"name": "lfm2.5-350m", "error": "access denied for blobs/…"}


def test_the_setting_defaults_off() -> None:
    from docie_bench.settings import Settings

    assert Settings().model_store_auto_publish is False
