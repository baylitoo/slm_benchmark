"""Security audit log: store round trip, the no-raw-value guarantee, and the API."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import docie_bench.api as api
from docie_bench.platform.security.audit_store import (
    AuditDependency,
    AuditFilters,
    AuditRecorder,
    SecurityAuditEvent,
    query_events,
    record_event,
    summary,
)
from docie_bench.security import tenant_guard
from docie_bench.storage.db import dispose_engine, init_engine, session_scope

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"


@pytest.fixture
def audit_database(tmp_path: Path):
    init_engine(f"sqlite:///{tmp_path / 'audit.db'}")
    yield
    dispose_engine()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from docie_bench import security
    from docie_bench.security import TenantQuotaManager

    monkeypatch.setattr(
        security,
        "get_quota_manager",
        lambda: TenantQuotaManager(
            api_keys={"key-a": TENANT_A, "key-b": TENANT_B},
            auth_required=True,
            requests_per_window=100,
            window_seconds=60,
            max_concurrent=10,
        ),
    )
    return TestClient(api.app)


def test_round_trip_pages_newest_first_and_summarizes(audit_database: None) -> None:
    recorder = AuditRecorder(tenant_id=TENANT_A, api_key_id=None, request_id="req-1")
    assert recorder("pii.detect", "flagged", entity_counts={"EMAIL": 2, "phone": 1}, latency_ms=12)
    assert recorder("anonymize", "masked", entity_counts={"EMAIL": 2}, input_chars=140)
    assert recorder("guardrails.check", "blocked")
    record_event(
        action="pii.detect", verdict="flagged", tenant_id=TENANT_B, entity_counts={"IBAN": 1}
    )

    first = query_events(tenant_id=TENANT_A, filters=AuditFilters(), limit=2)
    assert first["total"] == 3
    assert [e["action"] for e in first["events"]] == ["guardrails.check", "anonymize"]
    second = query_events(
        tenant_id=TENANT_A, filters=AuditFilters(), limit=2, cursor=first["next_cursor"]
    )
    assert [e["entity_counts"] for e in second["events"]] == [{"EMAIL": 2, "PHONE": 1}]
    assert second["next_cursor"] is None
    assert second["events"][0]["request_id"] == "req-1"

    counts = summary(tenant_id=TENANT_A, window_hours=24)
    assert counts["events"] == 3
    assert counts["blocked"] == 1
    assert counts["entities_masked"] == 2
    assert counts["by_entity_type"] == {"EMAIL": 4, "PHONE": 1}


def test_raw_values_never_reach_the_row_or_the_log(
    audit_database: None, caplog: pytest.LogCaptureFixture
) -> None:
    secret_email = "jane.doe@example.com"  # noqa: S105
    secret_card = "4111 1111 1111 1111"  # noqa: S105
    hostile_keys = [
        secret_email,
        secret_card,
        "FR76 3000 6000 0112 3456 7890 189",
        "FR7630006000011234567890189",
        "Jane Doe",
        "AB1234567",
    ]
    with caplog.at_level(logging.DEBUG):
        record_event(
            action="anonymize",
            verdict="masked",
            tenant_id=TENANT_A,
            entity_counts={**dict.fromkeys(hostile_keys, 1), "EMAIL": 1},
            text=f"Contact {secret_email}",
            mapping={"[EMAIL_1]": secret_email},
        )
        record_event(action="pii.detect", verdict=secret_email, tenant_id=TENANT_A)

    with session_scope() as session:
        assert session is not None
        rows = session.query(SecurityAuditEvent).all()
        stored = json.dumps(
            [{c.name: str(getattr(r, c.name)) for c in r.__table__.columns} for r in rows]
        )
    assert rows[0].entity_counts_json == {"EMAIL": 1}
    assert rows[1].verdict == "unknown"
    for secret in [*hostile_keys, "jane", "JANE", "FR76"]:
        assert secret not in stored
        assert secret not in caplog.text


def test_api_filters_scope_to_the_caller_and_reject_unknown_windows(
    audit_database: None, client: TestClient
) -> None:
    record_event(
        action="pii.detect", verdict="flagged", tenant_id=TENANT_A, entity_counts={"EMAIL": 1}
    )
    record_event(
        action="guardrails.check", verdict="blocked", tenant_id=TENANT_A, api_key_id="studio-key-1"
    )
    record_event(action="guardrails.check", verdict="blocked", tenant_id=TENANT_B)

    response = client.get(
        "/v1/security/audit", params={"verdict": "blocked"}, headers={"X-API-Key": "key-a"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["events"][0]["action"] == "guardrails.check"

    future = client.get(
        "/v1/security/audit",
        params={"since": "2999-01-01T00:00:00Z"},
        headers={"X-API-Key": "key-a"},
    )
    assert future.json()["total"] == 0
    by_action = client.get(
        "/v1/security/audit", params={"action": "pii.detect"}, headers={"X-API-Key": "key-a"}
    ).json()
    assert [e["entity_counts"] for e in by_action["events"]] == [{"EMAIL": 1}]
    by_key = client.get(
        "/v1/security/audit", params={"key": "studio-key-1"}, headers={"X-API-Key": "key-a"}
    ).json()
    assert [e["api_key_id"] for e in by_key["events"]] == ["studio-key-1"]

    summary_response = client.get(
        "/v1/security/audit/summary", params={"window": "24h"}, headers={"X-API-Key": "key-b"}
    )
    assert summary_response.json()["events"] == 1
    assert client.get(
        "/v1/security/audit/summary", params={"window": "2y"}, headers={"X-API-Key": "key-a"}
    ).status_code == 400


def test_a_failing_database_never_raises_into_the_caller(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from docie_bench.platform.security import audit_store

    def broken_scope():
        raise RuntimeError("connection lost while writing jane.doe@example.com")

    monkeypatch.setattr(audit_store, "session_scope", broken_scope)
    with caplog.at_level(logging.WARNING):
        assert record_event(action="pii.detect", verdict="flagged", tenant_id=TENANT_A) is False
    assert "jane.doe" not in caplog.text


def test_audit_dependency_binds_tenant_and_request_id(
    audit_database: None, client: TestClient
) -> None:
    app = FastAPI()

    @app.post("/check", dependencies=[Depends(tenant_guard)])
    def check(audit: AuditDependency) -> dict[str, bool]:
        # A colliding kwarg is ignored, never raised into the route.
        return {"ok": audit("guardrails.check", "allowed", request_id="spoofed", latency_ms=3)}

    response = TestClient(app).post(
        "/check", headers={"X-API-Key": "key-a", "X-Request-ID": "req-abc"}
    )
    assert response.json() == {"ok": True}
    row = query_events(tenant_id=TENANT_A, filters=AuditFilters())["events"][0]
    assert row["request_id"] == "req-abc"
    assert row["latency_ms"] == 3
