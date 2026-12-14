"""Document batch jobs: /v1/documents/batches API, per-file runner, exports."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from docie_bench import api
from docie_bench.platform.documents import batch_runner, batch_store
from docie_bench.storage.db import dispose_engine, init_engine
from docie_bench.studio import store as studio_store

CLASSIFY = "/v1/documents/classify"


@pytest.fixture(autouse=True)
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    init_engine(f"sqlite:///{tmp_path / 'batch.db'}")
    blobs = studio_store.ArtifactBlobStore(tmp_path / "artifacts")
    monkeypatch.setattr(studio_store, "default_blob_store", lambda: blobs)
    monkeypatch.setenv("DOCIE_DOCUMENT_BATCH_EXECUTION", "inline")
    yield blobs
    dispose_engine()


class FakePlatform:
    """Stands in for the platform's operation routes."""

    def __init__(self, routes: set[str]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self.fail: set[str] = set()
        self.throttle_once: set[str] = set()
        self.loading_once: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        text = body.get("text", "")
        self.calls.append((request.url.path, body, request.headers.get("x-api-key")))
        if text in self.throttle_once:
            self.throttle_once.discard(text)
            return httpx.Response(429, json={"detail": "slow down"}, headers={"Retry-After": "0"})
        if text in self.loading_once:
            self.loading_once.discard(text)
            detail = {"status": "loading", "deployment": "nuextract3", "eta_seconds": 0.0}
            return httpx.Response(202, json={"detail": detail})
        if text in self.fail:
            return httpx.Response(422, json={"detail": "no text found in the document"})
        return httpx.Response(200, json={"top": "invoice", "labels": [{"label": "invoice"}]})

    def runtime(self) -> batch_runner.Runtime:
        async def no_sleep(_: float) -> None:
            return None

        return batch_runner.Runtime(
            client_factory=lambda key: httpx.AsyncClient(
                transport=httpx.MockTransport(self.handler),
                base_url="http://platform.test",
                headers={"x-api-key": key} if key else {},
            ),
            routes=lambda: self.routes,
            sleep=no_sleep,
        )


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> FakePlatform:
    from docie_bench import security
    from docie_bench.security import TenantQuotaManager

    monkeypatch.setattr(
        security,
        "get_quota_manager",
        lambda: TenantQuotaManager(
            api_keys={"key-a": "tenant-a"},
            auth_required=True,
            requests_per_window=100,
            window_seconds=60,
            max_concurrent=10,
            issued_key_lookup=lambda k: ("tenant-b", "key-id-b") if k == "client-b" else None,
        ),
    )
    fake = FakePlatform({CLASSIFY})
    monkeypatch.setattr(batch_runner, "available_routes", lambda: fake.routes)
    monkeypatch.setattr(
        batch_runner, "resolve_credential", lambda c: {"tenant-a": "key-a"}.get(c.get("tenant_id"))
    )
    original = batch_runner.process_item

    async def process(job_id: str, position: int, runtime: Any = None) -> dict[str, Any]:
        return await original(job_id, position, fake.runtime())

    monkeypatch.setattr(batch_runner, "process_item", process)
    return fake


def _start(client: TestClient, files: dict[str, str], **form: str) -> dict[str, Any]:
    response = client.post(
        "/v1/documents/batches",
        headers={"x-api-key": "key-a"},
        data={"operation": "classify", **form},
        files=[("files", (name, text.encode(), "text/plain")) for name, text in files.items()],
    )
    assert response.status_code == 202, response.text
    return response.json()


def test_batch_runs_every_file_and_exports_results(platform: FakePlatform) -> None:
    platform.fail.add("not a document")
    client = TestClient(api.app)
    started = _start(
        client,
        {"a.txt": "Invoice INV-7", "b.txt": "not a document"},
        params=json.dumps({"backend": "rules"}),
        name="March intake",
    )
    assert started["mode"] == "inline"
    job_id = started["job"]["id"]

    job = client.get(f"/v1/documents/batches/{job_id}", headers={"x-api-key": "key-a"}).json()
    assert job["status"] == "completed"
    assert job["counts"] == {
        "total": 2, "pending": 0, "running": 0, "done": 1, "failed": 1, "cancelled": 0
    }
    failed = next(i for i in job["items"] if i["status"] == "failed")
    assert "no text found" in failed["error"]
    # Called as the job's owner, with the documents' text and the job's params.
    assert {c[2] for c in platform.calls} == {"key-a"}
    assert platform.calls[0][1]["backend"] == "rules"

    other = client.get(f"/v1/documents/batches/{job_id}", headers={"x-api-key": "client-b"})
    assert other.status_code == 404

    headers = {"x-api-key": "key-a"}
    jsonl = client.get(f"/v1/documents/batches/{job_id}/results?format=jsonl", headers=headers)
    rows = [json.loads(line) for line in jsonl.text.splitlines()]
    assert rows[0]["result"]["top"] == "invoice"
    assert rows[1]["result"] is None
    csv_url = f"/v1/documents/batches/{job_id}/results?format=csv"
    csv_text = client.get(csv_url, headers=headers).text
    assert csv_text.splitlines()[0].startswith("position,filename,status")
    assert "result.top" in csv_text.splitlines()[0]
    archive = client.get(f"/v1/documents/batches/{job_id}/results?format=zip", headers=headers)
    names = zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    assert "results.jsonl" in names
    assert "results/0000-a.txt.json" in names

    platform.fail.clear()
    retried = client.post(f"/v1/documents/batches/{job_id}/retry-failed", headers=headers)
    assert retried.status_code == 200, retried.text
    job = client.get(f"/v1/documents/batches/{job_id}", headers=headers).json()
    assert job["status"] == "completed"
    assert job["counts"]["done"] == 2
    assert next(i for i in job["items"] if i["filename"] == "b.txt")["attempts"] == 2


def test_missing_route_and_bad_params_are_clean_errors(
    platform: FakePlatform, database: studio_store.ArtifactBlobStore
) -> None:
    client = TestClient(api.app)
    headers = {"x-api-key": "key-a"}
    response = client.post(
        "/v1/documents/batches",
        headers=headers,
        data={"operation": "summarize", "params": "{}"},
        files=[("files", ("a.txt", b"hello", "text/plain"))],
    )
    assert response.status_code == 422
    assert "model" in response.json()["detail"]

    response = client.post(
        "/v1/documents/batches",
        headers=headers,
        data={"operation": "pii", "params": "{}"},
        files=[("files", ("a.txt", b"hello", "text/plain"))],
    )
    assert response.status_code == 501
    ops = {o["id"]: o["available"] for o in client.get(
        "/v1/documents/batches/operations", headers=headers
    ).json()}
    assert ops["classify"] is True
    assert ops["pii"] is False

    # A route that disappears between submit and run fails its file, not the job.
    relkey = database.put(name="note.txt", content=b"hi").relkey
    job = batch_store.create_job(
        tenant_id="tenant-a", name="x", operation="pii", params={}, source="upload",
        credential={"kind": "anonymous"}, mode="inline",
        files=[{"filename": "note.txt", "input_relkey": relkey}],
    )
    asyncio.run(batch_runner.run_job(job["id"]))
    items, _ = batch_store.list_items(job["id"])
    assert items[0]["status"] == "failed"
    assert "operation not available" in items[0]["error"]


def test_rate_limited_file_is_retried_and_cancel_stops_pending(
    platform: FakePlatform, database: studio_store.ArtifactBlobStore
) -> None:
    platform.throttle_once.add("Invoice INV-9")
    relkey = database.put(name="a.txt", content=b"Invoice INV-9").relkey
    job = batch_store.create_job(
        tenant_id="tenant-a", name="x", operation="classify", params={}, source="upload",
        credential={"kind": "operator", "tenant_id": "tenant-a"}, mode="inline",
        files=[{"filename": "a.txt", "input_relkey": relkey}],
    )
    asyncio.run(batch_runner.run_job(job["id"]))
    item = batch_store.list_items(job["id"])[0][0]
    assert item["status"] == "done"
    assert item["attempts"] == 2

    queued = batch_store.create_job(
        tenant_id="tenant-a", name="y", operation="classify", params={}, source="upload",
        credential={"kind": "anonymous"}, mode="inline",
        files=[{"filename": "a.txt", "input_relkey": relkey}] * 3,
    )
    cancelled = batch_store.cancel_job(queued["id"], tenant_id="tenant-a")
    assert cancelled is not None
    assert cancelled["counts"]["cancelled"] == 3
    calls = len(platform.calls)
    final = asyncio.run(batch_runner.run_job(queued["id"]))
    assert final is not None
    assert final["status"] == "cancelled"
    assert len(platform.calls) == calls


def test_gc_keeps_document_batch_inputs_results_and_outputs(
    database: studio_store.ArtifactBlobStore,
) -> None:
    from docie_bench.storage.db import get_session_factory

    put = database.put
    keys = [put(name=n, content=n.encode()).relkey for n in ("in.pdf", "r.json", "out.pdf")]
    job = batch_store.create_job(
        tenant_id="tenant-a", name="x", operation="redact", params={}, source="upload",
        credential={"kind": "anonymous"}, mode="inline",
        files=[{"filename": "in.pdf", "input_relkey": keys[0]}],
    )
    batch_store.start_item(job["id"], 0)
    batch_store.finish_item(
        job["id"], 0, status="done", result_relkey=keys[1], output_relkey=keys[2],
        output_name="out.pdf",
    )
    orphan = put(name="orphan.bin", content=b"junk").relkey

    studio_store.RunStore(get_session_factory(), database).gc(
        max_age_days=365, max_runs=10_000, orphan_grace_hours=0
    )

    assert all(database.exists(k) for k in keys)
    assert not database.exists(orphan)


def test_a_cold_model_202_is_retried_not_recorded_as_the_result(
    platform: FakePlatform, database: studio_store.ArtifactBlobStore
) -> None:
    platform.loading_once.add("Invoice INV-5")
    relkey = database.put(name="a.txt", content=b"Invoice INV-5").relkey
    job = batch_store.create_job(
        tenant_id="tenant-a", name="x", operation="classify", params={}, source="upload",
        credential={"kind": "anonymous"}, mode="inline",
        files=[{"filename": "a.txt", "input_relkey": relkey}],
    )
    asyncio.run(batch_runner.run_job(job["id"]))
    item = batch_store.list_items(job["id"])[0][0]
    assert item["status"] == "done"
    assert item["attempts"] == 2
    assert json.loads(database.read(item["result_ref"]))["top"] == "invoice"


def test_non_latin_job_name_exports_with_an_encoded_filename(platform: FakePlatform) -> None:
    client = TestClient(api.app)
    job_id = _start(client, {"a.txt": "Invoice INV-7"}, name="請求書")["job"]["id"]
    response = client.get(
        f"/v1/documents/batches/{job_id}/results?format=csv", headers={"x-api-key": "key-a"}
    )
    assert response.status_code == 200
    disposition = response.headers["content-disposition"]
    assert "filename*=UTF-8''%E8%AB%8B%E6%B1%82%E6%9B%B8.csv" in disposition


def test_retry_waits_for_files_still_running_after_a_cancel(
    platform: FakePlatform, database: studio_store.ArtifactBlobStore
) -> None:
    relkey = database.put(name="a.txt", content=b"Invoice INV-1").relkey
    job = batch_store.create_job(
        tenant_id="tenant-a", name="x", operation="classify", params={}, source="upload",
        credential={"kind": "anonymous"}, mode="inline",
        files=[{"filename": "a.txt", "input_relkey": relkey}] * 2,
    )
    batch_store.mark_job_running(job["id"])
    batch_store.start_item(job["id"], 0)  # still running when the job is cancelled
    batch_store.cancel_job(job["id"], tenant_id="tenant-a")
    retried = TestClient(api.app).post(
        f"/v1/documents/batches/{job['id']}/retry-failed", headers={"x-api-key": "key-a"}
    )
    assert retried.status_code == 409
    assert platform.calls == []


def test_bucket_objects_over_the_upload_limit_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docie_bench.platform.documents import batch_sources
    from docie_bench.settings import get_settings

    monkeypatch.setenv("DOCIE_BATCH_S3_BUCKETS", "intake")
    limit = get_settings().max_upload_bytes

    class Body:
        def __init__(self, size: int) -> None:
            self.size = size

        def read(self, amt: int | None = None) -> bytes:
            return b"x" * (self.size if amt is None else min(amt, self.size))

    class FakeS3:
        def get_paginator(self, _: str) -> Any:
            page = {"Contents": [{"Key": "in/big.pdf", "Size": limit + 1}]}
            return type("P", (), {"paginate": lambda self, **_: [page]})()

        def get_object(self, **_: Any) -> dict[str, Any]:
            return {"Body": Body(limit + 1)}  # grew after listing

    with pytest.raises(batch_sources.SourceError) as listed:
        batch_sources.list_objects("s3://intake/in/", suffixes={".pdf"}, limit=10, client=FakeS3())
    assert listed.value.status == 413
    with pytest.raises(batch_sources.SourceError) as fetched:
        batch_sources.fetch_object("s3://intake/in/", "in/big.pdf", client=FakeS3())
    assert fetched.value.status == 413


def test_anonymous_job_calls_run_as_the_submitting_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docie_bench import security
    from docie_bench.security import TenantContext, TenantQuotaManager

    monkeypatch.setattr(
        security,
        "get_quota_manager",
        lambda: TenantQuotaManager(
            api_keys={}, auth_required=False, requests_per_window=100,
            window_seconds=60, max_concurrent=10,
        ),
    )
    owner = TenantContext(tenant_id="anon:203.0.113.7", authenticated=False)
    job = batch_store.create_job(
        tenant_id=owner.tenant_id, name="x", operation="classify", params={}, source="upload",
        credential=batch_runner.credential_for(owner), mode="inline",
        files=[{"filename": "a.txt", "input_relkey": "k"}],
    )

    async def list_as_job_owner() -> Any:
        credential = batch_store.job_credential(job["id"])
        async with batch_runner.client_for(credential, None) as client:
            return (await client.get("/v1/documents/batches")).json()

    listed = asyncio.run(list_as_job_owner())
    assert [j["id"] for j in listed["jobs"]] == [job["id"]]
