"""Workflow triggers: signed webhooks, folder/bucket watchers and their idempotent poll."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform.workflows import trigger_functions, trigger_store, triggers_api
from docie_bench.platform.workflows.watchers import (
    S3WatchConfig,
    canonical_query,
    list_bucket,
    sigv4_headers,
)
from docie_bench.security import get_quota_manager
from docie_bench.settings import get_settings
from docie_bench.storage.db import dispose_engine, init_engine


class FakeSender:
    def __init__(self) -> None:
        self.events: list[Any] = []

    async def send(self, event: Any) -> list[str]:
        self.events.append(event)
        return [f"evt-{len(self.events)}"]


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    monkeypatch.setenv("ARTIFACT_STORE_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    monkeypatch.setenv("DOCIE_WORKFLOW_WATCH_ROOTS", str(inbox))
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    init_engine(f"sqlite:///{tmp_path / 'triggers.db'}")

    sender = FakeSender()

    async def fake_send(_client: Any, event: Any) -> list[str]:
        return await sender.send(event)

    monkeypatch.setattr(triggers_api, "send_or_503", fake_send)
    app = FastAPI()
    app.include_router(triggers_api.router)
    app.include_router(triggers_api.hooks_router)
    yield {"client": TestClient(app), "sender": sender, "inbox": inbox, "tmp": tmp_path}
    dispose_engine()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()


def _signed(secret: str, body: bytes, *, at: int | None = None) -> dict[str, str]:
    ts = str(at if at is not None else int(time.time()))
    return {
        "X-ADBI-Timestamp": ts,
        "X-ADBI-Signature": triggers_api.sign(secret, ts, body),
    }


def test_signed_webhook_starts_a_run_and_rejects_tampering(env: dict[str, Any]) -> None:
    client: TestClient = env["client"]
    created = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "Invoice inbox",
            "workflow": "invoice-intake",
            "kind": "webhook",
            "input": {"schema": "facture"},
        },
    )
    assert created.status_code == 201, created.text
    secret = created.json()["secret"]
    trigger = created.json()["trigger"]
    assert secret.startswith("whsec_")
    assert secret not in json.dumps(trigger)
    hook = trigger["hook_path"]

    body = json.dumps({"invoice_id": "INV-7"}).encode()
    headers = {**_signed(secret, body), "Content-Type": "application/json"}
    accepted = client.post(hook, content=body, headers=headers)
    assert accepted.status_code == 202, accepted.text
    event = env["sender"].events[-1]
    assert event.name == "workflows/run.requested"
    assert event.data["workflow"] == "invoice-intake"
    assert event.data["trigger"] == "api"
    assert event.data["input"]["invoice_id"] == "INV-7"
    assert event.data["input"]["schema"] == "facture"
    assert event.data["input"]["_trigger"]["id"] == trigger["id"]
    assert event.id.startswith(f"workflow-hook-{trigger['id']}-")

    tampered = client.post(hook, content=b'{"invoice_id": "INV-8"}', headers=headers)
    assert tampered.status_code == 401
    stale = {**_signed(secret, body, at=int(time.time()) - 3600), "Content-Type": "text/plain"}
    assert client.post(hook, content=body, headers=stale).status_code == 401

    pdf = b"%PDF-1.4 invoice"
    raw = client.post(
        hook,
        content=pdf,
        headers={
            **_signed(secret, pdf),
            "Content-Type": "application/pdf",
            "X-ADBI-Filename": "facture-07.pdf",
        },
    )
    assert raw.status_code == 202, raw.text
    file_ref = raw.json()["files"][0]
    assert file_ref["name"] == "facture-07.pdf"
    assert (env["tmp"] / "artifacts" / file_ref["relkey"]).read_bytes() == pdf

    rotated = client.post(f"/v1/workflows/triggers/{trigger['id']}/rotate-secret")
    assert rotated.status_code == 200
    assert client.post(hook, content=body, headers=_signed(secret, body)).status_code == 401
    fresh = rotated.json()["secret"]
    assert client.post(hook, content=body, headers=_signed(fresh, body)).status_code == 202


def test_signed_multipart_and_api_key_webhooks(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = env["client"]
    signed = client.post(
        "/v1/workflows/triggers",
        json={"name": "Scans", "workflow": "invoice-intake", "kind": "webhook"},
    ).json()
    hook = signed["trigger"]["hook_path"]
    upload = httpx.Request(
        "POST",
        f"http://testserver{hook}",
        files={"file": ("facture-10.pdf", b"%PDF-1.4 ten", "application/pdf")},
        data={"customer": "acme"},
    )
    body = upload.read()
    accepted = client.post(
        hook,
        content=body,
        headers={**_signed(signed["secret"], body), "Content-Type": upload.headers["content-type"]},
    )
    assert accepted.status_code == 202, accepted.text
    stored = accepted.json()["files"][0]
    assert (env["tmp"] / "artifacts" / stored["relkey"]).read_bytes() == b"%PDF-1.4 ten"
    assert env["sender"].events[-1].data["input"]["customer"] == "acme"

    monkeypatch.setenv("API_KEYS", json.dumps({"ops-key": "acme"}))
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    keyed = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "Partner",
            "workflow": "invoice-intake",
            "kind": "webhook",
            "auth": "api_key",
        },
    ).json()
    assert keyed["secret"] is None
    hook = keyed["trigger"]["hook_path"]
    assert client.post(hook, json={"invoice_id": "INV-9"}).status_code == 401
    assert client.post(hook, json={}, headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.post(hook, json={"invoice_id": "INV-9"}, headers={"X-API-Key": "ops-key"})
    assert ok.status_code == 202, ok.text


def test_folder_watch_records_a_baseline_then_fires_each_new_file_once(
    env: dict[str, Any],
) -> None:
    client: TestClient = env["client"]
    inbox: Path = env["inbox"]
    old = time.time() - 120
    existing = inbox / "already-there.pdf"
    existing.write_bytes(b"%PDF old")
    os.utime(existing, (old, old))

    outside = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "Elsewhere",
            "workflow": "invoice-intake",
            "kind": "folder_watch",
            "config": {"path": str(env["tmp"])},
        },
    )
    assert outside.status_code == 422

    created = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "Scanner drop",
            "workflow": "invoice-intake",
            "kind": "folder_watch",
            "config": {"path": str(inbox), "pattern": "*.pdf"},
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["secret"] is None
    sender = FakeSender()

    def poll() -> dict[str, int]:
        return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]

    assert poll()["fired"] == 0  # baseline: what was there is not a new arrival
    new = inbox / "facture-08.pdf"
    new.write_bytes(b"%PDF new")
    os.utime(new, (old, old))
    (inbox / "notes.txt").write_text("ignored by the pattern")

    assert poll()["fired"] == 1
    event = sender.events[0]
    trigger = event.data["input"]["_trigger"]
    assert trigger["source"]["key"] == "facture-08.pdf"
    assert trigger["files"][0]["name"] == "facture-08.pdf"
    assert event.id.startswith("workflow-trigger-")
    assert poll()["fired"] == 0  # idempotent: a second tick sends nothing
    assert len(sender.events) == 1

    tested = client.post(f"/v1/workflows/triggers/{created.json()['trigger']['id']}/test")
    assert tested.json()["ok"] is True
    assert tested.json()["total"] == 2
    assert trigger_store.list_triggers(None)[0]["fire_count"] == 1


def test_sigv4_signature_matches_botocore() -> None:
    pytest.importorskip("botocore")
    from botocore.auth import S3SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    at = dt.datetime(2026, 12, 14, 9, 30, tzinfo=dt.UTC)
    query = {"list-type": "2", "prefix": "in/facture 1"}
    ours = sigv4_headers(
        method="GET",
        host="rustfs:9000",
        path="/invoices",
        query=query,
        region="us-east-1",
        access_key_id="docie",
        secret_access_key="secret-key",  # noqa: S106 - test credential
        now=at,
    )
    request = AWSRequest(
        method="GET", url=f"http://rustfs:9000/invoices?{canonical_query(query)}"
    )
    request.context["timestamp"] = at.strftime("%Y%m%dT%H%M%SZ")
    request.headers["X-Amz-Date"] = ours["x-amz-date"]
    request.headers["X-Amz-Content-SHA256"] = ours["x-amz-content-sha256"]
    signer = S3SigV4Auth(Credentials("docie", "secret-key"), "s3", "us-east-1")
    # add_auth would stamp the current time; sign at the fixed one instead.
    to_sign = signer.string_to_sign(request, signer.canonical_request(request))
    theirs = signer.signature(to_sign, request)
    assert ours["Authorization"].rsplit("Signature=", 1)[1] == theirs


def test_bucket_listing_without_boto3_signs_with_sigv4() -> None:
    seen: list[httpx.Request] = []
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<IsTruncated>false</IsTruncated>"
        "<Contents><Key>in/facture-09.pdf</Key><ETag>&quot;abc&quot;</ETag>"
        "<Size>12</Size><LastModified>2026-12-01T10:00:00.000Z</LastModified></Contents>"
        "<Contents><Key>in/readme.txt</Key><ETag>&quot;def&quot;</ETag>"
        "<Size>3</Size><LastModified>2026-12-01T10:00:00.000Z</LastModified></Contents>"
        "</ListBucketResult>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=xml.encode())

    config = S3WatchConfig(
        endpoint_url="http://rustfs:9000",
        bucket="invoices",
        prefix="in/",
        access_key_id="docie",
        suffixes=[".pdf"],
    )
    objects, truncated = list_bucket(
        config, "secret-key", transport=httpx.MockTransport(handler), use_boto3=False
    )
    assert [o.key for o in objects] == ["in/facture-09.pdf"]
    assert not truncated
    assert objects[0].version == "abc"
    request = seen[0]
    assert request.url.path == "/invoices"
    assert request.url.params["list-type"] == "2"
    assert request.url.params["prefix"] == "in/"
    auth = request.headers["authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=docie/")
    assert "/us-east-1/s3/aws4_request" in auth
