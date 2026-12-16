"""A seed aimed at one node of the fleet is downloaded by that node (#595)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import docie_bench.storage.db as db
from docie_bench.security import get_quota_manager
from docie_bench.serving.catalog import ModelCatalog
from docie_bench.settings import get_settings
from docie_bench.studio.seed_store import ensure_seed_run_table, get_seed_run

GIB = 1 << 30
REPO = "LiquidAI/LFM2.5-350M-Instruct-GGUF"
# With auth off, the tenant is the caller's address.
TENANT = "anon:testclient"


@pytest.fixture
def central(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    from docie_bench.inngest.studio_api import deploy, runs
    from docie_bench.serving.node_identity import resolve_node_id

    monkeypatch.setenv("DOCIE_SERVING_HOME", str(tmp_path / "serving"))
    monkeypatch.setenv("DOCIE_SERVING_NODE_ID", "central")
    resolve_node_id.cache_clear()
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    (tmp_path / "serving").mkdir()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    db.dispose_engine()
    engine = db.init_engine(f"sqlite:///{tmp_path / 'catalog.db'}")
    if engine is not None:
        ensure_seed_run_table(engine)
    sent: list[Any] = []

    async def fake_send(client: object, event: Any) -> list[str]:
        sent.append(event)
        return ["evt-1"]

    monkeypatch.setattr(deploy, "send_or_503", fake_send)
    app = FastAPI()
    app.include_router(deploy.router, prefix="/v1/studio")
    app.include_router(runs.router, prefix="/v1/studio")
    for node in ("central", "rocky-llm"):
        ModelCatalog().publish_node_snapshot(
            node_id=node, total_bytes=8 * GIB, free_bytes=4 * GIB, source="cgroup", sum_rss_bytes=0
        )
    try:
        yield {"client": TestClient(app), "sent": sent}
    finally:
        db.dispose_engine()
        resolve_node_id.cache_clear()
        get_settings.cache_clear()
        get_quota_manager.cache_clear()


def _seed(client: TestClient, **extra: Any) -> Any:
    return client.post(
        "/v1/studio/seed-hf",
        json={"repo": REPO, "quant": "Q4_K_M", "name": "lfm2.5-350m", **extra},
    )


def test_a_seed_for_a_node_is_queued_for_it_and_followable_as_a_run(central):
    response = _seed(central["client"], node_id="rocky-llm")

    assert response.status_code == 200, response.text
    assert central["sent"] == []
    (request,) = ModelCatalog().pending_node_requests("rocky-llm")
    assert request["verb"] == "seed"
    assert request["deployment"] == "lfm2.5-350m"
    assert request["args"]["repo"] == REPO
    assert request["args"]["kind"] == "hf"
    assert request["args"]["channel"] == response.json()["channel"]
    assert response.json()["event_ids"] == [request["id"]]
    status = central["client"].get(f"/v1/studio/runs/{request['id']}").json()
    assert status[0]["status"] == "Running"


def test_a_seed_without_a_node_keeps_the_event_path(central):
    assert _seed(central["client"]).status_code == 200
    assert len(central["sent"]) == 1
    assert ModelCatalog().pending_node_requests("rocky-llm") == []


def test_an_unknown_node_is_refused(central):
    assert _seed(central["client"], node_id="nowhere").status_code == 404


def test_the_node_starts_a_seed_without_waiting_for_the_download(central):
    from docie_bench.serving.reconciler import ServingReconciler

    catalog = ModelCatalog()
    request = catalog.enqueue_node_request("central", "lfm2.5-350m", "seed", {"repo": REPO})
    started: list[dict[str, Any]] = []

    def execute(verb: str, name: str, args: dict[str, Any]) -> None:
        started.append(args)

    ServingReconciler._run_node_requests(SimpleNamespace(_request_executor=execute))  # type: ignore[arg-type]

    assert started == [{"repo": REPO, "request_id": request["id"]}]
    assert catalog.latest_node_requests(["lfm2.5-350m"])["lfm2.5-350m"]["status"] == "running"
    # A restart while it ran puts it back in the queue; the downloader resumes.
    assert catalog.requeue_running_node_requests("central") == 1
    assert [r["id"] for r in catalog.pending_node_requests("central")] == [request["id"]]


@pytest.mark.parametrize("fails", [False, True])
def test_the_node_records_the_outcome_on_the_request_and_the_run(central, monkeypatch, fails):
    from docie_bench.inngest import functions

    response = _seed(central["client"], node_id="central")
    (request,) = ModelCatalog().pending_node_requests("central")

    async def fake_seed(data: dict[str, Any], channel: str) -> dict[str, Any]:
        assert data["repo"] == REPO
        if fails:
            raise RuntimeError("disk full")
        return {"name": "lfm2.5-350m", "size_bytes": 1}

    monkeypatch.setattr(functions, "_run_seed_hf", fake_seed)
    ModelCatalog().start_node_request(request["id"])
    asyncio.run(functions.run_node_seed({**request["args"], "request_id": request["id"]}))

    row = ModelCatalog().latest_node_requests(["lfm2.5-350m"])["lfm2.5-350m"]
    run = get_seed_run(request["id"], tenant_id=TENANT)
    assert row["status"] == ("failed" if fails else "done")
    assert (row["error"] == "disk full") is fails
    assert run is not None
    assert run["status"] == ("failed" if fails else "completed")
    assert response.json()["event_ids"] == [request["id"]]


def test_the_download_record_exists_before_the_node_can_see_the_request(central, monkeypatch):
    seen: list[Any] = []
    enqueue = ModelCatalog.enqueue_node_request

    def spy(self: ModelCatalog, *args: Any, **kwargs: Any) -> Any:
        seen.append(get_seed_run(kwargs["request_id"], tenant_id=TENANT))
        return enqueue(self, *args, **kwargs)

    monkeypatch.setattr(ModelCatalog, "enqueue_node_request", spy)
    assert _seed(central["client"], node_id="rocky-llm").status_code == 200
    assert seen[0] is not None
    assert seen[0]["status"] == "running"


def test_a_seed_cut_off_by_shutdown_stays_resumable(central, monkeypatch):
    from docie_bench.inngest import functions

    _seed(central["client"], node_id="central")
    (request,) = ModelCatalog().pending_node_requests("central")

    async def cancelled(data: dict[str, Any], channel: str) -> dict[str, Any]:
        raise asyncio.CancelledError

    monkeypatch.setattr(functions, "_run_seed_hf", cancelled)
    ModelCatalog().start_node_request(request["id"])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(functions.run_node_seed({**request["args"], "request_id": request["id"]}))

    row = ModelCatalog().latest_node_requests(["lfm2.5-350m"])["lfm2.5-350m"]
    assert row["status"] == "running"
    assert ModelCatalog().requeue_running_node_requests("central") == 1


# --- the shared repository (#595 stage 2c) --------------------------------------


@pytest.fixture
def bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from docie_bench.serving import model_repository
    from docie_bench.serving.model_repository import LocalObjectStore, ModelRepository

    repository = ModelRepository(LocalObjectStore(tmp_path / "bucket"))
    monkeypatch.setattr(model_repository, "repository_from_settings", lambda: repository)
    src = tmp_path / "src.gguf"
    src.write_bytes(b"GGUF" + b"w" * 2048)
    digest = repository.publish(
        name="lfm2.5-350m", family="lfm2", kind="gguf", files=[("model", "model.gguf", src)]
    ).manifest_digest
    return SimpleNamespace(repository=repository, digest=digest)


def test_without_a_repository_a_node_seed_downloads_from_the_source(central):
    _seed(central["client"], node_id="rocky-llm")
    (request,) = ModelCatalog().pending_node_requests("rocky-llm")
    assert request["args"]["kind"] == "hf"
    assert "digest" not in request["args"]


def test_a_published_model_is_copied_from_the_repository_at_a_pinned_build(central, bucket):
    response = _seed(central["client"], node_id="rocky-llm")

    assert response.status_code == 200, response.text
    (request,) = ModelCatalog().pending_node_requests("rocky-llm")
    assert request["args"]["kind"] == "repository"
    assert request["args"]["digest"] == bucket.digest


def test_a_second_seed_for_the_same_node_follows_the_first(central):
    first = _seed(central["client"], node_id="rocky-llm").json()
    second = _seed(central["client"], node_id="rocky-llm").json()

    assert second["event_ids"] == first["event_ids"]
    assert len(ModelCatalog().pending_node_requests("rocky-llm")) == 1


def test_the_node_materializes_the_pinned_build(central, bucket, tmp_path, monkeypatch):
    from docie_bench.inngest import functions
    from docie_bench.serving.model_store import ModelStore

    monkeypatch.setenv("DOCIE_MODEL_STORE_DIR", str(tmp_path / "cache"))
    _seed(central["client"], node_id="central")
    (request,) = ModelCatalog().pending_node_requests("central")
    ModelCatalog().start_node_request(request["id"])

    asyncio.run(functions.run_node_seed({**request["args"], "request_id": request["id"]}))

    row = ModelCatalog().latest_node_requests(["lfm2.5-350m"])["lfm2.5-350m"]
    assert row["status"] == "done", row
    assert "lfm2.5-350m" in {e["name"] for e in ModelCatalog().list()}
    entry = ModelStore(tmp_path / "cache").entry("lfm2.5-350m")
    assert Path(entry.model_path).read_bytes() == (tmp_path / "src.gguf").read_bytes()
    run = get_seed_run(request["id"], tenant_id=TENANT)
    assert run is not None
    assert run["status"] == "completed"


def test_another_tenant_gets_its_own_seed_run(central, monkeypatch):
    from docie_bench.inngest.studio_api import deploy

    first = _seed(central["client"], node_id="rocky-llm").json()
    real = deploy._seed_on_node

    def as_other(kind: str, data: dict[str, Any], tenant: Any) -> Any:
        other = SimpleNamespace(tenant_id="tenant-b", api_key_id=None)
        return real(kind, {**data, "tenant_id": "tenant-b"}, other)

    monkeypatch.setattr(deploy, "_seed_on_node", as_other)
    second = _seed(central["client"], node_id="rocky-llm").json()

    assert second["event_ids"] != first["event_ids"]


def test_a_repository_that_cannot_start_falls_back_to_the_source(central, monkeypatch):
    from docie_bench.serving import model_repository

    def broken() -> Any:
        raise model_repository.ModelRepositoryError("boto3 is not installed")

    monkeypatch.setattr(model_repository, "repository_from_settings", broken)
    response = _seed(central["client"], node_id="rocky-llm")

    assert response.status_code == 200, response.text
    (request,) = ModelCatalog().pending_node_requests("rocky-llm")
    assert request["args"]["kind"] == "hf"
