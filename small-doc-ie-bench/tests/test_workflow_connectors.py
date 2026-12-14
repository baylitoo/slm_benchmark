from __future__ import annotations

import csv
import datetime as dt
import email
import hashlib
import hmac
import io
import json
import ssl
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform.workflows import connector_store, connectors_api
from docie_bench.platform.workflows.delivery import (
    Connector,
    DeliveryContext,
    Transports,
    deliver,
    to_csv,
    validate_config,
)
from docie_bench.security import TenantContext, tenant_guard
from docie_bench.settings import get_settings
from docie_bench.storage.db import dispose_engine, init_engine

NOW = dt.datetime(2026, 12, 14, 9, 30, 0, tzinfo=dt.UTC)
SECRET = "whsec-test-0123456789"  # noqa: S105


def _transports(handler: Any, sleeps: list[float], **extra: Any) -> Transports:
    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    return Transports(
        http_client=lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        sleep=sleep,
        now=lambda: NOW,
        **extra,
    )


def _webhook(**config: Any) -> Connector:
    return Connector(
        name="erp-hook",
        kind="webhook",
        config={"url": "https://erp.example.com/hooks/docs?token=abc", **config},
        secrets={"signing_secret": SECRET},
    )


async def test_webhook_signs_the_exact_body_and_retries_a_503() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(503 if len(seen) == 1 else 200)

    sleeps: list[float] = []
    ctx = DeliveryContext(workflow="invoices", run_id="wfr_1", step_id="send")
    transports = _transports(handler, sleeps)
    result = await deliver(_webhook(), [{"total": 12.5}], ctx, transports=transports)

    assert result.status == "succeeded"
    assert result.attempts == 2
    assert sleeps == [1.0]
    assert result.target == "https://erp.example.com/hooks/docs"  # query string not logged
    last = seen[-1]
    timestamp = last.headers["X-ADBI-Timestamp"]
    expected = hmac.new(
        SECRET.encode(), timestamp.encode() + b"." + last.content, hashlib.sha256
    ).hexdigest()
    assert last.headers["X-ADBI-Signature"] == f"sha256={expected}"
    assert seen[0].headers["X-ADBI-Delivery"] == last.headers["X-ADBI-Delivery"]
    assert json.loads(last.content)["data"] == [{"total": 12.5}]


async def test_webhook_authorization_is_a_secret_never_a_plain_header() -> None:
    with pytest.raises(ValueError, match="authorization"):
        validate_config(
            "webhook", {"url": "https://erp.example.com", "headers": {"Authorization": "Bearer x"}}
        )

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    connector = _webhook()
    connector.secrets["authorization"] = "Bearer erp-token"
    result = await deliver(connector, [{"a": 1}], transports=_transports(handler, []))

    assert result.status == "succeeded", result.error
    assert seen[0].headers["Authorization"] == "Bearer erp-token"


async def test_webhook_does_not_retry_a_client_error() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="bad payload")

    result = await deliver(
        _webhook(max_attempts=4), {"a": 1}, transports=_transports(handler, [])
    )

    assert result.status == "failed"
    assert result.attempts == 1
    assert len(calls) == 1
    assert result.response_status == 400
    assert result.error == "HTTP 400 Bad Request"  # body excerpt is never logged


async def test_webhook_redirect_is_not_a_delivery() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://login.example.com"})

    result = await deliver(_webhook(), {"a": 1}, transports=_transports(handler, []))

    assert result.status == "failed"
    assert result.attempts == 1


async def test_s3_key_comes_from_the_prefix_template() -> None:
    puts: list[dict[str, Any]] = []

    class FakeS3:
        def put_object(self, **kwargs: Any) -> None:
            puts.append(kwargs)

    connector = Connector(
        name="archive",
        kind="s3",
        config={
            "bucket": "docie-results",
            "access_key_id": "rustfs-key",
            "prefix": "{workflow}/{date}/{run_id}",
            "format": "csv",
        },
        secrets={"secret_access_key": "rustfs-secret"},
    )
    ctx = DeliveryContext(workflow="invoices", run_id="wfr_9", filename="out.csv")
    transports = _transports(lambda r: httpx.Response(200), [], s3_client=lambda c, s: FakeS3())
    rows = [{"supplier": "Acme", "total": 3}]
    result = await deliver(connector, rows, ctx, transports=transports)

    assert result.status == "succeeded"
    assert puts[0]["Key"] == "invoices/2026-12-14/wfr_9/out.csv"
    assert result.target == "s3://docie-results/invoices/2026-12-14/wfr_9/out.csv"
    assert puts[0]["Body"].decode() == "supplier,total\nAcme,3\n"


async def test_email_attaches_csv_that_parses_back() -> None:
    sent: list[Any] = []

    class FakeSMTP:
        def starttls(self, context: Any = None) -> None:
            sent.append(("starttls", context))

        def login(self, user: str, password: str) -> None:
            sent.append(("login", user, password))

        def send_message(self, message: Any) -> None:
            sent.append(message)

        def quit(self) -> None: ...

    connector = Connector(
        name="finance-mail",
        kind="email",
        config={
            "host": "smtp.example.com",
            "username": "bot",
            "from_address": "bot@example.com",
            "to": ["finance@example.com"],
        },
        secrets={"password": "smtp-pass"},
    )
    rows = [{"supplier": "Acme", "lines": [1, 2]}, {"supplier": "Globex", "total": 9}]
    transports = _transports(lambda r: httpx.Response(200), [], smtp=lambda c: FakeSMTP())
    ctx = DeliveryContext(workflow="invoices")
    result = await deliver(connector, rows, ctx, transports=transports)

    assert result.status == "succeeded", result.error
    tls_context = sent[0][1]
    assert tls_context.verify_mode == ssl.CERT_REQUIRED
    assert tls_context.check_hostname
    assert sent[1] == ("login", "bot", "smtp-pass")
    message = email.message_from_bytes(sent[2].as_bytes())
    assert message["Subject"] == "Workflow invoices results"
    attachment = next(p for p in message.walk() if p.get_filename())
    parsed = list(csv.DictReader(io.StringIO(attachment.get_payload(decode=True).decode())))
    assert parsed == [
        {"supplier": "Acme", "lines": "[1, 2]", "total": ""},
        {"supplier": "Globex", "lines": "", "total": "9"},
    ]
    assert to_csv({"a": 1}) == "a\n1\n"


async def test_email_partial_recipient_refusal_is_a_failed_delivery() -> None:
    class FakeSMTP:
        def starttls(self, context: Any = None) -> None: ...
        def send_message(self, message: Any) -> dict[str, tuple[int, bytes]]:
            return {"ops@example.com": (550, b"mailbox unavailable")}

        def quit(self) -> None: ...

    connector = Connector(
        name="finance-mail",
        kind="email",
        config={
            "host": "smtp.example.com",
            "from_address": "bot@example.com",
            "to": ["finance@example.com", "ops@example.com"],
        },
    )
    transports = _transports(lambda r: httpx.Response(200), [], smtp=lambda c: FakeSMTP())
    result = await deliver(connector, [{"a": 1}], transports=transports)

    assert result.status == "failed"
    assert "ops@example.com" in (result.error or "")


# --- API -------------------------------------------------------------------


@pytest.fixture
def database(tmp_path: Path):
    init_engine(f"sqlite:///{tmp_path / 'connectors.db'}")
    yield
    dispose_engine()


@pytest.fixture
def encryption_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _client(tenant: str, *, operator: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(connectors_api.router)
    app.dependency_overrides[tenant_guard] = lambda: TenantContext(
        tenant_id=tenant, authenticated=True, operator=operator
    )
    return TestClient(app)


def test_secrets_are_write_only_and_survive_a_blank_update(
    database: None, encryption_key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(204)

    async def fake_deliver(connector: Connector, payload: Any, ctx: DeliveryContext) -> Any:
        return await deliver(connector, payload, ctx, transports=_transports(handler, []))

    monkeypatch.setattr(connector_store, "deliver", fake_deliver)
    acme = _client("acme")
    created = acme.post(
        "/v1/workflows/connectors",
        json={
            "name": "erp-hook",
            "kind": "webhook",
            "config": {"url": "https://erp.example.com/in"},
            "secrets": {"signing_secret": SECRET},
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["secrets_set"] == ["signing_secret"]

    updated = acme.put(
        "/v1/workflows/connectors/erp-hook",
        json={"config": {"url": "https://erp.example.com/v2"}, "secrets": {"signing_secret": ""}},
    )
    assert updated.status_code == 200
    assert updated.json()["secrets_set"] == ["signing_secret"]

    tested = acme.post("/v1/workflows/connectors/erp-hook/test")
    assert tested.json()["status"] == "succeeded"
    assert str(received[0].url) == "https://erp.example.com/v2"
    assert received[0].headers["X-ADBI-Signature"].startswith("sha256=")

    log = acme.get("/v1/workflows/connectors/deliveries").json()
    assert [(d["connector"], d["status"], d["test"]) for d in log] == [
        ("erp-hook", "succeeded", True)
    ]
    for path in ("/v1/workflows/connectors", "/v1/workflows/connectors/erp-hook"):
        assert SECRET not in acme.get(path).text
    assert SECRET not in json.dumps(log)

    other = _client("globex")
    assert other.get("/v1/workflows/connectors").json()["connectors"] == []
    assert other.post("/v1/workflows/connectors/erp-hook/test").status_code == 404
    assert other.get("/v1/workflows/connectors/deliveries").json() == []


def test_secret_without_encryption_key_is_refused(
    database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("API_KEY_ENCRYPTION_KEY", raising=False)
    get_settings.cache_clear()
    response = _client("acme").post(
        "/v1/workflows/connectors",
        json={
            "name": "archive",
            "kind": "s3",
            "config": {"bucket": "docie-results", "access_key_id": "rustfs-key"},
            "secrets": {"secret_access_key": "x"},
        },
    )
    assert response.status_code == 503
    assert "API_KEY_ENCRYPTION_KEY" in response.json()["detail"]
    bad = _client("acme").post(
        "/v1/workflows/connectors",
        json={
            "name": "bad",
            "kind": "s3",
            "config": {"bucket": "docie-results", "prefix": "{tenant}/"},
        },
    )
    assert bad.status_code == 422


async def test_deliver_step_runner_never_crosses_tenants(
    database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.append(request)
        return httpx.Response(200)

    async def fake_deliver(connector: Connector, payload: Any, ctx: DeliveryContext) -> Any:
        return await deliver(connector, payload, ctx, transports=_transports(handler, []))

    monkeypatch.setattr(connector_store, "deliver", fake_deliver)
    for tenant, host in (("acme", "erp.acme.example"), ("globex", "erp.globex.example")):
        created = _client(tenant).post(
            "/v1/workflows/connectors",
            json={"name": "erp-hook", "kind": "webhook", "config": {"url": f"https://{host}/in"}},
        )
        assert created.status_code == 201, created.text
    _client("acme").post(
        "/v1/workflows/connectors",
        json={"name": "acme-only", "kind": "webhook", "config": {"url": "https://erp.acme.example/x"}},
    )

    globex_step = connector_store.deliver_step_runner("globex")
    outcome = await globex_step(
        {"connector": "erp-hook", "payload": {"total": 3}, "workflow": "inv", "run_id": "wfr_7"}
    )
    assert outcome["status"] == "succeeded"
    assert posted[-1].url.host == "erp.globex.example"
    assert json.loads(posted[-1].content)["run_id"] == "wfr_7"
    with pytest.raises(RuntimeError, match="'acme-only' does not exist"):
        await globex_step({"connector": "acme-only", "payload": {}})

    # The API is per tenant too: an operator key does not widen it.
    operator = _client("globex", operator=True)
    assert operator.post("/v1/workflows/connectors/acme-only/test").status_code == 404
    assert [c["name"] for c in operator.get("/v1/workflows/connectors").json()["connectors"]] == [
        "erp-hook"
    ]
    assert len(posted) == 1


def test_s3_connector_without_credentials_is_refused(
    database: None, encryption_key: None
) -> None:
    acme = _client("acme")
    no_key_id = acme.post(
        "/v1/workflows/connectors",
        json={"name": "archive", "kind": "s3", "config": {"bucket": "docie-results"}},
    )
    no_secret = acme.post(
        "/v1/workflows/connectors",
        json={
            "name": "archive",
            "kind": "s3",
            "config": {"bucket": "docie-results", "access_key_id": "rustfs-key"},
        },
    )
    assert no_key_id.status_code == 422
    assert no_secret.status_code == 422
    assert "secret_access_key" in no_secret.json()["detail"]
