"""Microsoft 365 mailbox trigger (email_graph) against a scripted Graph (#757)."""

from __future__ import annotations

import asyncio
import ipaddress
import json
from collections.abc import Iterator
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform import egress
from docie_bench.platform.workflows import graph_mail, trigger_functions, triggers_api
from docie_bench.platform.workflows.watchers import WatchError
from docie_bench.security import get_quota_manager
from docie_bench.settings import get_settings
from docie_bench.storage.db import dispose_engine, init_engine

SECRET = "app-secret-value"  # noqa: S105 - test credential
TENANT = "11111111-2222-3333-4444-555555555555"
CLIENT_ID = "66666666-7777-8888-9999-000000000000"
DELTA = "https://graph.microsoft.com/v1.0/delta-next?token="
LATER = "2099-01-01T09:00:00Z"


class FakeSender:
    def __init__(self) -> None:
        self.events: list[Any] = []

    async def send(self, event: Any) -> list[str]:
        self.events.append(event)
        return [f"evt-{len(self.events)}"]


def _eml(subject: str, attachment: bytes | None) -> bytes:
    msg = EmailMessage()
    msg["From"] = "Supplier <billing@supplier.fr>"
    msg["To"] = "ap@adbi.fr"
    msg["Subject"] = subject
    msg.set_content("Please find the invoice attached.")
    if attachment is not None:
        msg.add_attachment(
            attachment, maintype="application", subtype="pdf", filename="facture.pdf"
        )
    return msg.as_bytes()


class FakeGraph:
    """Pages are served in order; each new round of the delta link serves the next list."""

    def __init__(self) -> None:
        self.rounds: list[list[dict[str, Any]]] = []
        self.mime: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.token_requests = 0
        self.expire_next = False
        self.fail_next = False
        self.started_with: list[dict[str, list[str]]] = []

    def message(
        self,
        mid: str,
        subject: str,
        *,
        attachment: bytes | None = b"%PDF-1.4",
        received: str = LATER,
    ) -> dict:
        self.mime[mid] = _eml(subject, attachment)
        return {
            "id": mid,
            "subject": subject,
            "receivedDateTime": received,
            # Graph leaves inline attachments out of this flag.
            "hasAttachments": False,
            "internetMessageId": f"<{mid}@supplier.fr>",
            "from": {"emailAddress": {"name": "Supplier", "address": "billing@supplier.fr"}},
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        self.calls.append((request.method, f"{request.headers['host']}{url.path}"))
        if url.path.endswith("/oauth2/v2.0/token"):
            self.token_requests += 1
            form = parse_qs(request.content.decode())
            assert form["client_secret"] == [SECRET]
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        assert request.headers["authorization"] == "Bearer tok"
        if url.path.endswith("/messages/delta") or url.path.endswith("/delta-next"):
            if url.path.endswith("/messages/delta"):
                self.started_with.append(parse_qs(urlsplit(str(url)).query))
            if self.fail_next:
                self.fail_next = False
                return httpx.Response(503, json={"error": {"code": "ServiceUnavailable"}})
            if url.path.endswith("/delta-next") and self.expire_next:
                self.expire_next = False
                return httpx.Response(410, json={"error": {"code": "syncStateNotFound"}})
            page = self.rounds.pop(0) if self.rounds else []
            return httpx.Response(200, json={"value": page, "@odata.deltaLink": DELTA + "x"})
        if url.path.endswith("/$value"):
            mid = url.path.split("/messages/")[1].split("/")[0]
            return httpx.Response(200, content=self.mime[mid])
        if request.method == "PATCH":
            assert json.loads(request.content) == {"isRead": True}
            return httpx.Response(200, json={})
        if url.path.endswith("/mailFolders/inbox"):
            return httpx.Response(
                200, json={"displayName": "Inbox", "totalItemCount": 12, "unreadItemCount": 3}
            )
        return httpx.Response(404, json={"error": {"code": "ErrorItemNotFound"}})


@pytest.fixture
def graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    monkeypatch.setenv("ARTIFACT_STORE_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    # An operator allow-list for other destinations must not block Graph.
    monkeypatch.setenv(egress.HOSTS_ENV, "api.example.com")
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    init_engine(f"sqlite:///{tmp_path / 'triggers.db'}")
    monkeypatch.setattr(egress, "resolve", lambda host: [ipaddress.ip_address("20.190.160.1")])
    fake = FakeGraph()
    egress.configure_http_transports(httpx.MockTransport(fake), httpx.MockTransport(fake))
    graph_mail._tokens.clear()
    app = FastAPI()
    app.include_router(triggers_api.router)
    yield {"client": TestClient(app), "fake": fake}
    egress.configure_http_transports(None, None)
    dispose_engine()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()


def _create(client: TestClient, **config: Any) -> dict[str, Any]:
    created = client.post(
        "/v1/workflows/triggers",
        json={
            "name": "AP mailbox (M365)",
            "workflow": "invoice-intake",
            "kind": "email_graph",
            "client_secret": SECRET,
            "config": {
                "tenant": TENANT,
                "client_id": CLIENT_ID,
                "mailbox": "ap@adbi.fr",
                **config,
            },
        },
    )
    assert created.status_code == 201, created.text
    assert SECRET not in created.text
    return created.json()["trigger"]


def _poll(sender: FakeSender) -> dict[str, int]:
    return asyncio.run(trigger_functions.poll_all(client=sender))  # type: ignore[arg-type]


def test_new_messages_fire_once_and_the_first_poll_starts_from_now(graph):
    fake: FakeGraph = graph["fake"]
    trigger = _create(
        graph["client"], subject_pattern="facture", extensions=["pdf"], post_action="mark_read"
    )
    assert trigger["has_credential"] is True
    sender = FakeSender()

    fake.rounds.append([fake.message("old", "facture old")])
    _poll(sender)
    # The first round asks only for messages received from now on.
    assert "receivedDateTime ge" in fake.started_with[0]["$filter"][0]
    first = fake.message("m1", "facture 2026-118")
    skipped = fake.message("m2", "newsletter")
    fake.rounds.append([first, skipped])
    counts = _poll(sender)
    # Graph sends m1 again when it changes (the post-action marks it read).
    fake.rounds.append([{**first, "isRead": True}])
    again = _poll(sender)

    assert [e.data["input"]["_trigger"]["source"]["message_id"] for e in sender.events] == [
        "<old@supplier.fr>",
        "<m1@supplier.fr>",
    ]
    assert counts["fired"] == 1
    assert counts["seen"] == 1
    assert again["fired"] == 0
    files = sender.events[1].data["input"]["_trigger"]["files"]
    assert [f["name"] for f in files] == ["facture.pdf", "message.eml"]
    assert ("PATCH", "graph.microsoft.com/v1.0/users/ap@adbi.fr/messages/m1") in fake.calls
    assert fake.token_requests == 1


def test_an_expired_change_token_restarts_from_the_newest_message_without_refiring(graph):
    fake: FakeGraph = graph["fake"]
    _create(graph["client"])
    sender = FakeSender()
    _poll(sender)
    message = fake.message("m1", "facture")
    fake.rounds.append([message])
    _poll(sender)

    fake.expire_next = True
    fake.rounds.append([message])
    counts = _poll(sender)

    assert counts["fired"] == 0
    assert len(sender.events) == 1
    assert fake.started_with[-1]["$filter"] == ["receivedDateTime ge 2099-01-01T09:00:00Z"]


def test_a_failed_first_poll_retries_the_same_window(graph):
    fake: FakeGraph = graph["fake"]
    _create(graph["client"])
    sender = FakeSender()
    fake.fail_next = True
    assert _poll(sender)["failed"] == 1
    fake.rounds.append([fake.message("m1", "facture")])
    _poll(sender)

    assert len(sender.events) == 1
    # The retry reads the stored first link: same lower bound as the failed poll.
    assert len(fake.started_with) == 2
    assert fake.started_with[0] == fake.started_with[1]


def test_read_state_changes_on_mail_older_than_the_trigger_start_no_run(graph):
    fake: FakeGraph = graph["fake"]
    _create(graph["client"])
    sender = FakeSender()
    _poll(sender)
    fake.rounds.append([fake.message("old", "facture", received="2020-01-01T09:00:00Z")])
    counts = _poll(sender)

    assert counts["fired"] == 0
    assert sender.events == []


def test_an_expired_token_before_any_message_replays_existing_mail_when_asked(graph):
    fake: FakeGraph = graph["fake"]
    _create(graph["client"], fire_existing=True)
    sender = FakeSender()
    _poll(sender)
    fake.expire_next = True
    fake.rounds.append([fake.message("m1", "facture", received="2020-01-01T09:00:00Z")])
    _poll(sender)

    assert "$filter" not in fake.started_with[-1]
    assert len(sender.events) == 1


def test_a_stored_link_outside_graph_is_never_sent_the_token():
    with pytest.raises(WatchError, match="does not point at Microsoft Graph"):
        graph_mail._check_link("https://attacker.example/delta?token=x")
    with pytest.raises(WatchError):
        graph_mail._check_link("http://graph.microsoft.com/v1.0/x")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mailbox", "ap@adbi.fr/../../admin"),
        ("folder", "inbox/../../x"),
        ("tenant", "contoso.com/evil?"),
        ("client_id", "not-a-guid"),
    ],
)
def test_path_fields_are_validated_before_they_reach_a_url(graph, field, value):
    config = {"tenant": TENANT, "client_id": CLIENT_ID, "mailbox": "ap@adbi.fr", field: value}
    response = graph["client"].post(
        "/v1/workflows/triggers",
        json={
            "name": "x",
            "workflow": "invoice-intake",
            "kind": "email_graph",
            "client_secret": SECRET,
            "config": config,
        },
    )
    assert response.status_code == 422


def test_connection_test_signs_in_and_describes_the_folder(graph):
    response = graph["client"].post(
        "/v1/workflows/triggers/test-connection",
        json={
            "kind": "email_graph",
            "client_secret": SECRET,
            "config": {"tenant": TENANT, "client_id": CLIENT_ID, "mailbox": "ap@adbi.fr"},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert "Inbox holds 12 messages, 3 unread" in body["detail"]
