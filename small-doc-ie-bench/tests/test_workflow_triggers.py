"""Workflow triggers: signed webhooks, folder/bucket watchers and their idempotent poll."""

from __future__ import annotations

import asyncio
import datetime as dt
import ipaddress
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

from docie_bench.platform import egress
from docie_bench.platform.workflows import trigger_functions, trigger_store, triggers_api
from docie_bench.platform.workflows.watchers import (
    S3WatchConfig,
    WatchedObject,
    WatchError,
    canonical_query,
    list_bucket,
    read_bucket_object,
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


@pytest.fixture
def rustfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """An in-cluster object store the operator allows over plain HTTP."""
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16;http")
    monkeypatch.setattr(egress, "resolve", lambda host: [ipaddress.ip_address("10.20.0.9")])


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


def test_bucket_listing_without_boto3_signs_with_sigv4(rustfs: None) -> None:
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


# ---------------------------------------------------------------------------
# IMAP mailboxes
# ---------------------------------------------------------------------------


class FakeImap:
    """The slice of ``imaplib.IMAP4`` the mailbox poll uses, with the server
    behaviour that matters: ``UID n:*`` always includes the highest UID, and
    ``BODY.PEEK[]`` leaves flags alone."""

    password = "app-password"  # noqa: S105 - the fake server's account

    def __init__(self, uidvalidity: int = 3_000_000_001) -> None:
        self.caps = "IMAP4rev1 UIDPLUS MOVE"
        self.uidvalidity = uidvalidity
        self.folders: dict[str, dict[int, tuple[bytes, set[str]]]] = {"INBOX": {}, "Processed": {}}
        self.uidnext = {"INBOX": 1, "Processed": 1}
        self.selected = ""
        self.readonly = True
        self.peeked: list[int] = []

    def deliver(self, raw: bytes, folder: str = "INBOX") -> int:
        uid = self.uidnext[folder]
        self.folders[folder][uid] = (raw, set())
        self.uidnext[folder] = uid + 1
        return uid

    def renumber(self) -> None:
        self.uidvalidity += 1
        old = list(self.folders["INBOX"].values())
        self.folders["INBOX"] = {}
        self.uidnext["INBOX"] = 1
        for raw, flags in old:
            self.folders["INBOX"][self.deliver(raw)] = (raw, flags)

    @staticmethod
    def _name(quoted: str) -> str:
        return quoted.strip('"')

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        import imaplib

        if password != self.password:
            raise imaplib.IMAP4.error(b"[AUTHENTICATIONFAILED] Invalid credentials")
        return "OK", [b"Logged in"]

    def logout(self) -> tuple[str, list[bytes]]:
        return "BYE", [b""]

    def capability(self) -> tuple[str, list[bytes]]:
        return "OK", [self.caps.encode()]

    def xatom(self, name: str, *args: str) -> tuple[str, list[bytes]]:
        assert (name, args[0]) == ("UID", "EXPUNGE")
        box = self.folders[self.selected]
        uid = int(args[1])
        if "\\Deleted" in box[uid][1]:
            del box[uid]
        return "OK", [b""]

    def status(self, mailbox: str, names: str) -> tuple[str, list[bytes]]:
        name = self._name(mailbox)
        if name not in self.folders:
            return "NO", [b"Mailbox doesn't exist"]
        box = self.folders[name]
        unseen = sum(1 for _raw, flags in box.values() if "\\Seen" not in flags)
        line = (
            f'"{name}" (MESSAGES {len(box)} UIDNEXT {self.uidnext[name]} '
            f"UIDVALIDITY {self.uidvalidity} UNSEEN {unseen})"
        )
        return "OK", [line.encode()]

    def select(self, mailbox: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        self.selected = self._name(mailbox)
        self.readonly = readonly
        return "OK", [str(len(self.folders[self.selected])).encode()]

    def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
        import imaplib

        assert command in imaplib.Commands, f"imaplib would refuse {command}"
        box = self.folders[self.selected]
        if command == "SEARCH":
            start = int(args[1].split()[1].split(":")[0])
            uids = [u for u in box if u >= start] or ([max(box)] if box else [])
            return "OK", [" ".join(str(u) for u in sorted(uids)).encode()]
        uid = int(args[0])
        if command == "FETCH":
            if uid not in box:
                return "OK", [None]
            raw = box[uid][0]
            if args[1] == "(RFC822.SIZE)":
                return "OK", [f"1 (UID {uid} RFC822.SIZE {len(raw)})".encode()]
            assert args[1] == "(BODY.PEEK[])"
            self.peeked.append(uid)
            return "OK", [(f"1 (UID {uid} BODY[] {{{len(raw)}}}".encode(), raw), b")"]
        assert not self.readonly, f"{command} on a read-only folder"
        if command == "STORE":
            box[uid][1].add(args[2].strip("()"))
            return "OK", [b""]
        if command == "COPY":
            self.deliver(box[uid][0], self._name(args[1]))
            return "OK", [b""]
        if command == "MOVE":
            raw, _flags = box.pop(uid)
            self.deliver(raw, self._name(args[1]))
            return "OK", [b""]
        raise AssertionError(f"unexpected UID {command}")


def _mail(
    subject: str,
    *,
    sender: str = "factures@acme.fr",
    attachments: tuple[tuple[str, bytes], ...] = (),
    html: str | None = None,
    padding: int = 0,
) -> bytes:
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["From"] = f"ACME Compta <{sender}>"
    msg["To"] = "ap@adbi.fr"
    msg["Subject"] = subject
    msg["Date"] = "Mon, 14 Dec 2026 09:00:00 +0100"
    msg["Message-ID"] = f"<{abs(hash(subject))}@acme.fr>"
    if html is not None:
        msg.set_content(html, subtype="html")
    else:
        msg.set_content("Bonjour,\nveuillez trouver la facture ci-jointe." + " " * padding)
    for name, content in attachments:
        maintype, subtype = (
            ("application", "pdf") if name.endswith(".pdf") else ("image", "png")
        )
        msg.add_attachment(content, maintype=maintype, subtype=subtype, filename=name)
    return msg.as_bytes()


@pytest.fixture
def imap(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> FakeImap:
    from docie_bench.platform.workflows import email_watch

    server = FakeImap()
    monkeypatch.setattr(email_watch, "connect", lambda config: server)
    return server


def _mailbox_trigger(client: TestClient, **config: Any) -> dict[str, Any]:
    created = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "AP mailbox",
            "workflow": "invoice-intake",
            "kind": "email_imap",
            "password": FakeImap.password,
            "config": {"host": "imap.acme.fr", "username": "ap@adbi.fr", **config},
        },
    )
    assert created.status_code == 201, created.text
    assert FakeImap.password not in created.text
    return created.json()["trigger"]


def test_mailbox_fires_one_run_per_new_matching_message_across_restarts(
    env: dict[str, Any], imap: FakeImap
) -> None:
    import hashlib

    trigger = _mailbox_trigger(
        env["client"],
        subject_pattern="facture|invoice",
        extensions=["pdf"],
        max_size_mb=1,
        post_action="mark_seen",
    )
    assert trigger["has_credential"] is True
    sender = FakeSender()

    def poll() -> dict[str, int]:
        return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]

    pdf = b"%PDF-1.4 facture 2026-118"
    imap.deliver(_mail("Facture 2026-117", attachments=(("old.pdf", pdf),)))
    assert poll()["fired"] == 0  # baseline: mail already there is not new
    assert imap.peeked == []

    match = imap.deliver(_mail("Facture 2026-118", attachments=(("f-118.pdf", pdf),)))
    imap.deliver(_mail("Newsletter", attachments=(("promo.pdf", pdf),)))
    imap.deliver(_mail("Facture scannée", attachments=(("scan.png", b"\x89PNG"),)))
    imap.deliver(_mail("Facture 2026-119 lourde", attachments=(("big.pdf", b"0" * 1_200_000),)))
    html = imap.deliver(
        _mail(
            "Invoice INV-7",
            html="<html><style>p{}</style><body><p>Total&nbsp;: 120 EUR</p></body></html>",
            attachments=(("inv-7.pdf", pdf),),
        )
    )

    assert poll()["fired"] == 2
    first, second = sender.events
    meta = first.data["input"]["_trigger"]
    assert meta["kind"] == "email_imap"
    assert meta["email"]["subject"] == "Facture 2026-118"
    assert meta["email"]["from"] == "ACME Compta <factures@acme.fr>"
    assert meta["email"]["message_id"].endswith("@acme.fr>")
    assert "facture ci-jointe" in meta["email"]["text"]
    assert meta["source"]["uid"] == match
    names = [f["name"] for f in meta["files"]]
    assert names == ["f-118.pdf", f"message-{match}.eml"]
    assert meta["files"][0]["sha256"] == hashlib.sha256(pdf).hexdigest()
    assert all(f["relkey"] for f in meta["files"])
    assert second.data["input"]["_trigger"]["email"]["text"] == "Total : 120 EUR"
    assert imap.folders["INBOX"][match][1] == {"\\Seen"}
    assert imap.folders["INBOX"][html][1] == {"\\Seen"}
    untouched = [f for uid, (_r, f) in imap.folders["INBOX"].items() if uid not in {match, html}]
    assert untouched == [set()] * 4
    view = trigger_store.get_trigger(trigger["id"])
    assert "larger than 1 MB" in (view["last_error"] or "")

    assert poll()["fired"] == 0
    # A restarted process reads the cursor back from the database.
    dispose_engine()
    init_engine(f"sqlite:///{env['tmp'] / 'triggers.db'}")
    assert poll()["fired"] == 0
    imap.deliver(_mail("Facture 2026-120", attachments=(("f-120.pdf", pdf),)))
    assert poll()["fired"] == 1
    assert len({e.id for e in sender.events}) == 3
    assert trigger_store.get_trigger(trigger["id"])["fire_count"] == 3


def test_mailbox_uidvalidity_change_rebaselines_and_move_post_action(
    env: dict[str, Any], imap: FakeImap
) -> None:
    trigger = _mailbox_trigger(
        env["client"], post_action="move", move_to="Processed", fire_existing=True
    )
    sender = FakeSender()

    def poll() -> dict[str, int]:
        return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]

    imap.deliver(_mail("Facture A"))
    imap.deliver(_mail("Facture B"))
    assert poll()["fired"] == 2  # fire_existing: what is already there starts runs
    assert imap.folders["INBOX"] == {}
    assert len(imap.folders["Processed"]) == 2

    imap.deliver(_mail("Facture C"))
    imap.deliver(_mail("Facture D"))
    imap.renumber()
    assert poll()["fired"] == 0  # renumbered folder: new baseline, never a replay
    assert trigger_store.get_cursor(trigger["id"]) == (imap.uidvalidity, 2)
    imap.deliver(_mail("Facture E"))
    assert poll()["fired"] == 1
    subjects = [e.data["input"]["_trigger"]["email"]["subject"] for e in sender.events]
    assert subjects == ["Facture A", "Facture B", "Facture E"]


def test_mailbox_connection_test_and_validation(env: dict[str, Any], imap: FakeImap) -> None:
    client: TestClient = env["client"]
    config = {"host": "imap.acme.fr", "username": "ap@adbi.fr", "folder": "INBOX"}
    imap.deliver(_mail("Facture A"))
    imap.deliver(_mail("Facture B"))
    imap.folders["INBOX"][1][1].add("\\Seen")

    ok = client.post(
        "/v1/workflows/triggers/test-connection",
        json={"config": config, "password": FakeImap.password},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["ok"] is True
    assert (ok.json()["total"], "1 unseen" in ok.json()["detail"]) == (2, True)

    refused = client.post(
        "/v1/workflows/triggers/test-connection", json={"config": config, "password": "wrong"}
    )
    assert refused.json()["ok"] is False
    assert "AUTHENTICATIONFAILED" in refused.json()["detail"]

    missing = client.post(
        "/v1/workflows/triggers/test-connection",
        json={"config": {**config, "folder": "Archive"}, "password": FakeImap.password},
    )
    assert missing.json()["ok"] is False

    base = {"name": "AP", "workflow": "invoice-intake", "kind": "email_imap"}
    no_password = client.post("/v1/workflows/triggers", json={**base, "config": config})
    assert no_password.status_code == 422
    bad_regex = client.post(
        "/v1/workflows/triggers",
        json={**base, "password": "x", "config": {**config, "subject_pattern": "(unclosed"}},
    )
    assert bad_regex.status_code == 422
    no_target = client.post(
        "/v1/workflows/triggers",
        json={**base, "password": "x", "config": {**config, "post_action": "move"}},
    )
    assert no_target.status_code == 422


def test_mailbox_skips_unparseable_messages_and_moves_without_the_move_extension(
    env: dict[str, Any], imap: FakeImap, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docie_bench.platform.workflows import email_watch

    imap.caps = "IMAP4rev1 UIDPLUS"
    trigger = _mailbox_trigger(env["client"], post_action="move", move_to="Processed")
    sender = FakeSender()
    real_parse = email_watch.parse_message

    def parse(raw: bytes) -> Any:
        if b"Corrompu" in raw:
            raise ValueError("bad MIME")
        return real_parse(raw)

    monkeypatch.setattr(email_watch, "parse_message", parse)

    def poll() -> dict[str, int]:
        return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]

    assert poll()["fired"] == 0
    bad = imap.deliver(_mail("Corrompu"))
    imap.deliver(_mail("Facture F"))
    assert poll()["fired"] == 1
    assert "could not be parsed" in (trigger_store.get_trigger(trigger["id"])["last_error"] or "")
    assert poll()["fired"] == 0  # the bad message is not retried
    assert list(imap.folders["INBOX"]) == [bad]
    assert len(imap.folders["Processed"]) == 1


def test_unreadable_objects_do_not_starve_later_arrivals(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = env["client"]
    inbox: Path = env["inbox"]
    created = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "Scanner drop",
            "workflow": "invoice-intake",
            "kind": "folder_watch",
            "config": {"path": str(inbox)},
        },
    )
    assert created.status_code == 201, created.text
    sender = FakeSender()

    def poll() -> dict[str, int]:
        return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]

    poll()
    monkeypatch.setattr(trigger_functions, "MAX_FIRES_PER_TICK", 1)
    real_read = trigger_functions.read_source

    def read(trigger: dict[str, Any], obj: Any) -> bytes:
        if obj.key.startswith("locked"):
            raise WatchError("permission denied")
        return real_read(trigger, obj)

    monkeypatch.setattr(trigger_functions, "read_source", read)
    for i, name in enumerate(["locked-1.pdf", "locked-2.pdf", "facture-10.pdf"]):
        path = inbox / name
        path.write_bytes(b"%PDF")
        stamp = time.time() - 300 + i
        os.utime(path, (stamp, stamp))
    assert poll()["fired"] == 1
    assert sender.events[0].data["input"]["_trigger"]["source"]["key"] == "facture-10.pdf"


def test_bucket_read_is_pinned_to_the_listed_revision(rustfs: None) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.headers.get("if-match") != '"abc"':
            return httpx.Response(412, content=b"<Error><Code>PreconditionFailed</Code></Error>")
        return httpx.Response(200, content=b"%PDF listed")

    config = S3WatchConfig(endpoint_url="http://rustfs:9000", bucket="invoices", access_key_id="k")
    listed = WatchedObject(
        key="in/f.pdf", version="abc", size=11, modified=dt.datetime.now(dt.UTC)
    )
    transport = httpx.MockTransport(handler)
    assert read_bucket_object(config, "s", listed, transport=transport, use_boto3=False) == (
        b"%PDF listed"
    )
    overwritten = WatchedObject(key="in/f.pdf", version="old", size=11, modified=listed.modified)
    with pytest.raises(WatchError, match="412"):
        read_bucket_object(config, "s", overwritten, transport=transport, use_boto3=False)


def test_public_webhook_router_is_mounted_outside_the_tenant_guard(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from docie_bench.api import app

    monkeypatch.setenv("AUTH_REQUIRED", "true")
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    # No API key: the guard would answer 401; the hook route itself answers 404.
    response = TestClient(app).post("/v1/workflows/hooks/trg_missing", content=b"{}")
    assert response.status_code == 404
    assert response.json()["detail"] == "trigger not found"


def test_every_stored_trigger_file_is_owned_by_the_trigger_tenant(
    env: dict[str, Any], imap: FakeImap, monkeypatch: pytest.MonkeyPatch
) -> None:
    owners: list[tuple[str, str]] = []
    monkeypatch.setattr(
        trigger_functions, "record_owner", lambda relkey, tenant: owners.append((relkey, tenant))
    )
    client: TestClient = env["client"]
    hook = client.post(
        "/v1/workflows/triggers",
        json={"name": "Inbox", "workflow": "invoice-intake", "kind": "webhook"},
    ).json()
    pdf = b"%PDF-1.4 facture"
    sent = client.post(
        hook["trigger"]["hook_path"],
        content=pdf,
        headers={**_signed(hook["secret"], pdf), "Content-Type": "application/pdf"},
    )
    assert sent.status_code == 202, sent.text

    trigger = _mailbox_trigger(client, fire_existing=True)
    imap.deliver(_mail("Facture G", attachments=(("g.pdf", pdf),)))
    sender = FakeSender()
    assert asyncio.run(trigger_functions.poll_all(client=sender))["fired"] == 1  # type: ignore[arg-type]

    stored = [f["relkey"] for f in sent.json()["files"]] + [
        f["relkey"] for f in sender.events[0].data["input"]["_trigger"]["files"]
    ]
    assert len(stored) == 3  # webhook upload, attachment, .eml
    tenant = trigger["tenant_id"]
    assert sorted(owners) == sorted((relkey, tenant) for relkey in stored)


@pytest.mark.parametrize(
    ("name", "wire"),
    [
        ("INBOX", "INBOX"),
        ("Factures reçues", "Factures re&AOc-ues"),
        ("Entwürfe", "Entw&APw-rfe"),
        ("R&D", "R&-D"),
        ("日本語", "&ZeVnLIqe-"),
        ("Archive/2026", "Archive/2026"),
    ],
)
def test_folder_names_are_sent_in_modified_utf7(name: str, wire: str) -> None:
    from docie_bench.platform.workflows import email_watch

    assert email_watch.encode_mailbox_name(name) == wire
    assert email_watch.quote_mailbox(name) == f'"{wire}"'
