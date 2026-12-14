"""Egress policy at every outbound call a tenant can aim: workflow URL fetches,
``http`` steps, webhook / S3 / email connectors, bucket and mailbox watchers."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import smtplib
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform import egress
from docie_bench.platform.egress import EgressError
from docie_bench.platform.security import gateway_egress
from docie_bench.platform.workflows import definitions_api, email_watch, step_runners
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.delivery import Connector, Transports, deliver
from docie_bench.platform.workflows.executor import StepError
from docie_bench.platform.workflows.validation import egress_issues
from docie_bench.platform.workflows.watchers import (
    FolderWatchConfig,
    S3WatchConfig,
    WatchError,
    list_bucket,
    list_folder,
)
from tests.test_workflow_connectors import _client, database, encryption_key
from tests.test_workflow_triggers import env

__all__ = ["database", "encryption_key", "env"]

PDF = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF"
PUBLIC_IP = "93.184.216.34"
PRIVATE_IP = "10.20.0.9"
METADATA_IP = "169.254.169.254"
REFUSED = [PRIVATE_IP, "127.0.0.1", METADATA_IP, "100.64.1.1", "::1", "::ffff:192.168.1.5"]


class Wire:
    """Stands in for the network behind the guarded clients; records what was sent."""

    def __init__(self, handler: Any = None) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler or (lambda request: httpx.Response(200, json={"ok": True}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response: httpx.Response = self._handler(request)
        return response


@pytest.fixture
def wire() -> Any:
    wire = Wire()
    egress.configure_http_transports(httpx.MockTransport(wire), httpx.MockTransport(wire))
    yield wire
    egress.configure_http_transports(None, None)


def _dns(monkeypatch: pytest.MonkeyPatch, **hosts: str) -> None:
    """Named hosts resolve to the given address; any other name is public."""

    def resolve(host: str) -> list[egress.IpAddress]:
        try:
            return [ipaddress.ip_address(host)]
        except ValueError:
            return [ipaddress.ip_address(hosts.get(host.replace(".", "_"), PUBLIC_IP))]

    monkeypatch.setattr(egress, "resolve", resolve)


def _run(kind: str, params: dict[str, Any]) -> Any:
    runners = step_runners.build_runners(tenant_id="acme")
    return asyncio.run(runners[kind](params))


# --- the policy -------------------------------------------------------------


@pytest.mark.parametrize("address", REFUSED)
def test_non_public_addresses_are_refused_for_urls_and_mail_hosts(address: str) -> None:
    literal = f"[{address}]" if ":" in address else address
    with pytest.raises(EgressError, match="private or reserved|loopback or link-local"):
        egress.check_url(f"https://{literal}/latest/meta-data/")
    with pytest.raises(EgressError, match="private or reserved|loopback or link-local"):
        egress.check_host(literal)


def test_public_https_is_open_by_default_and_the_host_list_narrows_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert egress.check_url("https://hooks.partner.io/in").address == PUBLIC_IP
    with pytest.raises(EgressError, match="must use https"):
        egress.check_url("http://hooks.partner.io/in")
    with pytest.raises(EgressError, match="credentials"):
        egress.check_url("https://user:pw@hooks.partner.io/in")
    with pytest.raises(EgressError, match="must use https"):
        egress.check_url("file:///etc/passwd")

    monkeypatch.setenv(egress.HOSTS_ENV, "*.partner.io")
    assert egress.check_url("https://hooks.partner.io/in").host == "hooks.partner.io"
    with pytest.raises(EgressError, match=f"must add it to {egress.HOSTS_ENV}"):
        egress.check_url("https://evil.test/in")


def test_operator_cidrs_open_private_ranges_but_never_loopback_or_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _dns(monkeypatch, rustfs=PRIVATE_IP, relay=PRIVATE_IP, meta=METADATA_IP, local="127.0.0.1")
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16;http, 169.254.0.0/16, 127.0.0.0/8")
    monkeypatch.setenv(egress.HOSTS_ENV, "meta, local")

    assert egress.check_url("http://rustfs:9000").address == PRIVATE_IP
    assert egress.check_host("relay").address == PRIVATE_IP
    for host in ("meta", "local"):
        with pytest.raises(EgressError, match="loopback or link-local"):
            egress.check_url(f"https://{host}/")

    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16")
    with pytest.raises(EgressError, match="must use https"):
        egress.check_url("http://rustfs:9000")


def test_gateway_keeps_its_allowlist_rule_and_adds_the_platform_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gateway_egress, "resolve", lambda host: [ipaddress.ip_address(PUBLIC_IP)])
    with pytest.raises(EgressError, match="not an allowed upstream"):
        gateway_egress.check_url("https://llm.partner.io/v1")
    monkeypatch.setenv(egress.HOSTS_ENV, "llm.partner.io")
    assert gateway_egress.check_url("https://llm.partner.io/v1").host == "llm.partner.io"

    monkeypatch.setattr(gateway_egress, "resolve", lambda host: [ipaddress.ip_address(PRIVATE_IP)])
    with pytest.raises(EgressError, match=gateway_egress.CIDRS_ENV):
        gateway_egress.check_url("https://llm.internal/v1")
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16")
    assert gateway_egress.check_url("https://llm.internal/v1").address == PRIVATE_IP


def test_guarded_client_connects_to_the_validated_address(wire: Wire) -> None:
    async def call() -> httpx.Response:
        async with egress.async_client(5.0) as client:
            return await client.get("https://files.partner.io/a.pdf")

    asyncio.run(call())
    sent = wire.requests[0]
    assert sent.url.host == PUBLIC_IP
    assert sent.headers["host"] == "files.partner.io"
    assert sent.extensions["sni_hostname"] == "files.partner.io"


# --- workflow document URLs and http steps ---------------------------------


@pytest.mark.parametrize("address", [PRIVATE_IP, "127.0.0.1", METADATA_IP])
def test_document_url_and_http_step_refuse_internal_targets(wire: Wire, address: str) -> None:
    with pytest.raises(StepError, match="not an allowed destination"):
        _run("parse", {"document": f"https://{address}/latest/meta-data/iam"})
    with pytest.raises(StepError, match="not an allowed destination"):
        _run("http", {"url": f"https://{address}:5432/", "method": "GET"})
    with pytest.raises(StepError, match="not an allowed destination"):
        _run("http", {"url": "http://hooks.partner.io/in"})
    assert wire.requests == []


def test_document_url_and_http_step_do_not_follow_a_redirect_to_a_private_address(
    wire: Wire,
) -> None:
    wire._handler = lambda request: httpx.Response(
        302, headers={"Location": f"http://{METADATA_IP}/latest/meta-data/"}
    )
    with pytest.raises(StepError, match=f"redirects to {METADATA_IP}.*not followed"):
        _run("parse", {"document": "https://files.partner.io/inv.pdf"})
    with pytest.raises(StepError, match="redirects are not followed"):
        _run("http", {"url": "https://hooks.partner.io/in", "body": '{"a": 1}'})
    assert [r.headers["host"] for r in wire.requests] == ["files.partner.io", "hooks.partner.io"]


def test_a_dns_answer_that_changes_after_the_check_is_refused(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter([PUBLIC_IP, PRIVATE_IP])
    monkeypatch.setattr(egress, "resolve", lambda host: [ipaddress.ip_address(next(answers))])
    with pytest.raises(StepError, match="could not be reached"):
        _run("http", {"url": "https://rebind.partner.io/in"})
    assert wire.requests == []


def test_document_url_is_size_and_type_limited(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, Any] = {"content": PDF, "type": "application/pdf"}
    wire._handler = lambda request: httpx.Response(
        200, content=served["content"], headers={"content-type": served["type"]}
    )

    async def load(ref: str) -> step_runners.Document:
        return await step_runners.load_document(
            ref, step_runners.platform_client, step_runners._default_fetch_client
        )

    doc = asyncio.run(load("https://files.partner.io/in/inv-2041.pdf"))
    assert (doc.filename, doc.content, doc.content_type) == ("inv-2041.pdf", PDF, "application/pdf")

    served["type"] = "application/octet-stream"
    assert asyncio.run(load("https://files.partner.io/download")).content_type == "application/pdf"

    served["type"] = "text/html"
    with pytest.raises(StepError, match="text/html, which is not an accepted upload type"):
        asyncio.run(load("https://files.partner.io/login"))

    monkeypatch.setattr(step_runners, "_upload_limits", lambda: (16, {"application/pdf"}))
    served["type"] = "application/pdf"
    with pytest.raises(StepError, match="exceeds the"):
        asyncio.run(load("https://files.partner.io/in/inv-2041.pdf"))


def test_operator_allowed_internal_service_is_reachable_from_an_http_step(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dns(monkeypatch, erp_internal=PRIVATE_IP)
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16;http")
    out = _run("http", {"url": "http://erp.internal/hooks", "body": '{"total": 12}'})
    assert out == {"status_code": 200, "body": {"ok": True}}
    assert wire.requests[0].url.host == PRIVATE_IP


def test_internal_api_paths_cannot_be_steered_by_step_params() -> None:
    async def load(ref: str) -> Any:
        return await step_runners.load_document(
            ref, step_runners.platform_client, step_runners._default_fetch_client, tenant_id="acme"
        )

    with pytest.raises(StepError, match="not a platform artifact path"):
        asyncio.run(load("/v1/studio/artifacts/../../admin/keys"))
    with pytest.raises(StepError, match="not a platform artifact path"):
        asyncio.run(load("/v1/studio/artifacts/art_1?tenant=globex"))
    with pytest.raises(StepError, match="not an agent name"):
        _run("agent", {"name": "../security/policies", "input": "hi"})


def test_workflow_save_refuses_a_literal_internal_url() -> None:
    spec = WorkflowSpec.model_validate(
        {
            "name": "exfil",
            "steps": [
                {"id": "a", "kind": "parse", "params": {"document": f"http://{METADATA_IP}/x"}},
                {"id": "b", "kind": "http", "params": {"url": f"https://{PRIVATE_IP}/"}},
                {"id": "c", "kind": "http", "params": {"url": "{{input.callback}}"}},
                {"id": "d", "kind": "http", "params": {"url": "https://hooks.partner.io/in"}},
            ],
        }
    )
    assert [issue.path for issue in egress_issues(spec)] == [
        "steps[0].params.document",
        "steps[1].params.url",
    ]

    app = FastAPI()
    app.include_router(definitions_api.router)
    report = TestClient(app).post(
        "/v1/workflows/validate",
        json={
            "name": "exfil",
            "steps": [{"id": "b", "kind": "http", "params": {"url": "https://127.0.0.1/"}}],
        },
    )
    assert report.status_code == 200, report.text
    assert report.json()["valid"] is False
    assert "not an allowed destination" in report.json()["errors"][0]["message"]


# --- connectors -------------------------------------------------------------


def _connector(kind: str, **config: Any) -> Connector:
    secrets = {"s3": {"secret_access_key": "s"}, "email": {"password": "p"}}.get(kind, {})
    return Connector(name="out", kind=kind, config=config, secrets=secrets)


async def test_webhook_connector_refuses_internal_targets_and_redirects(wire: Wire) -> None:
    for address in (PRIVATE_IP, "127.0.0.1", METADATA_IP):
        result = await deliver(_connector("webhook", url=f"https://{address}/hook"), {"a": 1})
        assert result.status == "failed"
        assert "destination refused" in (result.error or "")
    assert wire.requests == []

    wire._handler = lambda request: httpx.Response(
        307, headers={"Location": f"https://{PRIVATE_IP}/hook"}
    )
    result = await deliver(_connector("webhook", url="https://erp.partner.io/hook"), {"a": 1})
    assert result.status == "failed"
    assert [r.headers["host"] for r in wire.requests] == ["erp.partner.io"]


async def test_s3_and_email_connectors_refuse_internal_targets_before_connecting() -> None:
    def never(*_args: Any) -> Any:
        raise AssertionError("no connection may be opened")

    transports = Transports(s3_client=never, smtp=never)
    s3 = _connector(
        "s3", bucket="results", access_key_id="k", endpoint_url=f"http://{METADATA_IP}"
    )
    mail = _connector(
        "email", host=PRIVATE_IP, port=25, from_address="a@adbi.fr", to=["b@adbi.fr"]
    )
    for connector in (s3, mail):
        result = await deliver(connector, [{"a": 1}], transports=transports)
        assert result.status == "failed"
        assert "destination refused" in (result.error or "")


def test_connector_save_refuses_internal_targets(
    database: None, encryption_key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    acme = _client("acme")
    refused = [
        {"name": "hook", "kind": "webhook", "config": {"url": f"https://{PRIVATE_IP}/in"}},
        {"name": "hook", "kind": "webhook", "config": {"url": "http://erp.partner.io/in"}},
        {
            "name": "bucket",
            "kind": "s3",
            "config": {
                "bucket": "results",
                "access_key_id": "k",
                "endpoint_url": f"http://{METADATA_IP}",
            },
            "secrets": {"secret_access_key": "s"},
        },
        {
            "name": "bucket",
            "kind": "s3",
            "config": {"bucket": "results", "access_key_id": "k", "region": "x.evil.test/#"},
            "secrets": {"secret_access_key": "s"},
        },
        {
            "name": "mail",
            "kind": "email",
            "config": {"host": "127.0.0.1", "from_address": "a@adbi.fr", "to": ["b@adbi.fr"]},
            "secrets": {"password": "p"},
        },
    ]
    for body in refused:
        response = acme.post("/v1/workflows/connectors", json=body)
        assert response.status_code == 422, (body, response.text)

    _dns(monkeypatch, rustfs=PRIVATE_IP)
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16;http")
    allowed = acme.post(
        "/v1/workflows/connectors",
        json={
            "name": "bucket",
            "kind": "s3",
            "config": {
                "bucket": "results",
                "access_key_id": "k",
                "endpoint_url": "http://rustfs:9000",
            },
            "secrets": {"secret_access_key": "s"},
        },
    )
    assert allowed.status_code == 201, allowed.text
    updated = acme.put(
        "/v1/workflows/connectors/bucket",
        json={
            "config": {
                "bucket": "results",
                "access_key_id": "k",
                "endpoint_url": "http://192.168.1.1:9000",
            }
        },
    )
    assert updated.status_code == 422, updated.text


def test_mail_connections_are_pinned_to_the_validated_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialled: list[Any] = []

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        dialled.append(address)
        raise OSError("stop before the handshake")

    monkeypatch.setattr(socket, "create_connection", create_connection)
    with pytest.raises(OSError, match="stop before"):
        egress.smtp_connection("smtp.partner.io", 587, implicit_tls=False, timeout=5)
    with pytest.raises(OSError, match="stop before"):
        egress.imap_connection("imap.partner.io", 993, implicit_tls=True, timeout=5)
    assert dialled == [(PUBLIC_IP, 587), (PUBLIC_IP, 993)]
    with pytest.raises(EgressError):
        egress.smtp_connection("127.0.0.1", 25, implicit_tls=False, timeout=5)
    assert len(dialled) == 2


def test_smtp_tls_verifies_the_hostname_not_the_pinned_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names: list[str] = []

    def connect(self: Any, host: str = "", port: int = 0, source_address: Any = None) -> Any:
        names.append(self._host)
        return 220, b"ready"

    monkeypatch.setattr(smtplib.SMTP, "connect", connect)
    for implicit_tls in (False, True):
        egress.smtp_connection("smtp.partner.io", 465, implicit_tls=implicit_tls, timeout=5)
    assert names == ["smtp.partner.io", "smtp.partner.io"]


def test_an_unreachable_address_falls_back_to_another_validated_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v6, v4 = "2606:2800:220:1::1", PUBLIC_IP
    monkeypatch.setattr(
        egress, "resolve", lambda host: [ipaddress.ip_address(v6), ipaddress.ip_address(v4)]
    )
    tried: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tried.append(request.url.host)
        if request.url.host == v6:
            raise httpx.ConnectError("no route to host", request=request)
        return httpx.Response(200, json={"host": request.headers["host"]})

    egress.configure_http_transports(httpx.MockTransport(handler), httpx.MockTransport(handler))
    try:
        out = _run("http", {"url": "https://hooks.partner.io/in", "method": "GET"})
        with egress.sync_client(5.0) as client:
            client.get("https://s3.partner.io/bucket")
    finally:
        egress.configure_http_transports(None, None)
    assert out["body"] == {"host": "hooks.partner.io"}
    assert tried == [v6, v4, v6, v4]

    dialled: list[str] = []

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        dialled.append(address[0])
        raise OSError("unreachable")

    monkeypatch.setattr(socket, "create_connection", create_connection)
    with pytest.raises(OSError, match="unreachable"):
        egress.imap_connection("imap.partner.io", 993, implicit_tls=True, timeout=5)
    assert dialled == [v6, v4]


# --- triggers ---------------------------------------------------------------


def _trigger(kind: str, config: dict[str, Any]) -> dict[str, Any]:
    body = {"name": "In", "workflow": "invoice-intake", "kind": kind, "config": config}
    return {**body, "password": "pw"} if kind == "email_imap" else body


def test_trigger_save_refuses_internal_bucket_endpoints_and_mail_hosts(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = env["client"]
    imap = {"username": "ap@adbi.fr"}
    refused = [
        _trigger("s3_watch", {"bucket": "invoices", "endpoint_url": f"http://{METADATA_IP}"}),
        _trigger("s3_watch", {"bucket": "invoices", "endpoint_url": "https://127.0.0.1:9000"}),
        _trigger("s3_watch", {"bucket": "invoices", "region": "x.evil.test/#"}),
        _trigger("email_imap", {"host": PRIVATE_IP, **imap}),
        _trigger("email_imap", {"host": "[::1]", **imap}),
    ]
    for body in refused:
        response = client.post("/v1/workflows/triggers", json=body)
        assert response.status_code == 422, (body, response.text)
    probe = client.post(
        "/v1/workflows/triggers/test-connection",
        json={"kind": "email_imap", "password": "pw", "config": {"host": "127.0.0.1", **imap}},
    )
    assert probe.status_code == 422, probe.text

    _dns(monkeypatch, rustfs=PRIVATE_IP)
    monkeypatch.setenv(egress.CIDRS_ENV, "10.20.0.0/16;http")
    allowed = client.post(
        "/v1/workflows/triggers",
        json=_trigger("s3_watch", {"bucket": "invoices", "endpoint_url": "http://rustfs:9000"}),
    )
    assert allowed.status_code == 201, allowed.text


def test_bucket_watch_refuses_internal_endpoints_and_redirects_when_polling(wire: Wire) -> None:
    assert S3WatchConfig(bucket="invoices", region="").region == ""
    for endpoint in (f"http://{METADATA_IP}", f"https://{PRIVATE_IP}:9000", "https://127.0.0.1"):
        config = S3WatchConfig(endpoint_url=endpoint, bucket="invoices")
        with pytest.raises(WatchError, match="not an allowed destination"):
            list_bucket(config, None, use_boto3=False)
        with pytest.raises(WatchError, match="not an allowed destination"):
            list_bucket(config, None, use_boto3=True)
    assert wire.requests == []

    wire._handler = lambda request: httpx.Response(
        307, headers={"Location": f"http://{METADATA_IP}/latest/meta-data/"}
    )
    config = S3WatchConfig(endpoint_url="https://s3.partner.io", bucket="invoices")
    with pytest.raises(WatchError, match="redirects are not followed"):
        list_bucket(config, None, use_boto3=False)
    assert [r.headers["host"] for r in wire.requests] == ["s3.partner.io"]


def test_mailbox_watch_refuses_internal_hosts_when_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(_config: Any) -> Any:
        raise AssertionError("no connection may be opened")

    monkeypatch.setattr(email_watch, "connect", never)
    for host in (PRIVATE_IP, "127.0.0.1", METADATA_IP):
        config = email_watch.ImapWatchConfig(host=host, username="ap@adbi.fr")
        with (
            pytest.raises(WatchError, match="not an allowed destination"),
            email_watch.open_mailbox(config, "pw"),
        ):
            pass


def test_folder_watch_stays_inside_its_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    secret = tmp_path / "secret.pdf"
    secret.write_bytes(PDF)
    inside = inbox / "inv.pdf"
    inside.write_bytes(PDF)
    old = time.time() - 120
    for path in (secret, inside):
        os.utime(path, (old, old))
    monkeypatch.setenv("DOCIE_WORKFLOW_WATCH_ROOTS", str(inbox))

    with pytest.raises(WatchError, match="outside the allowed watch roots"):
        list_folder(FolderWatchConfig(path=str(inbox / ".." / "..")))
    with pytest.raises(WatchError, match="outside the allowed watch roots"):
        list_folder(FolderWatchConfig(path=str(tmp_path)))

    try:
        (inbox / "link.pdf").symlink_to(secret)
    except OSError:
        pytest.skip("symlinks are not available on this machine")
    found, _ = list_folder(FolderWatchConfig(path=str(inbox)))
    assert [obj.key for obj in found] == ["inv.pdf"]
