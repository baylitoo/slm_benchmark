"""Retention rules, purge and right-to-erasure (/v1/security/retention, /erasure)."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from docie_bench.platform.security.erasure import SubjectMatcher, normalize
from docie_bench.security import get_quota_manager
from docie_bench.settings import get_settings
from docie_bench.storage.db import (
    ExtractionAudit,
    ReviewTask,
    dispose_engine,
    init_engine,
    session_scope,
)
from docie_bench.studio.models import AgentRunRecord, BatchItem, BatchRun, ExtractionRunResult
from docie_bench.studio.store import default_blob_store
from docie_bench.studio_session import mint

OPERATOR = {"X-API-Key": "operator-secret"}
NOW = dt.datetime.now(dt.UTC)
EMAIL = "Jane.Doe@Example.com"
PHONE = "06 12 34 56 78"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("API_KEYS", "operator-secret:ops")
    monkeypatch.setenv("STUDIO_SESSION_SECRET", "test-session-secret")
    monkeypatch.setenv("ARTIFACT_STORE_DIR", str(tmp_path / "artifacts"))
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    init_engine(f"sqlite:///{tmp_path / 'retention.db'}")
    from docie_bench.api import app

    with TestClient(app) as test_client:
        yield test_client
    dispose_engine()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()


def _days_ago(days: int) -> dt.datetime:
    return NOW - dt.timedelta(days=days)


def _result(event_id: str, tenant: str, days: int, output: dict[str, Any]) -> ExtractionRunResult:
    return ExtractionRunResult(
        event_id=event_id,
        tenant_id=tenant,
        status="completed",
        output_json=output,
        created_at=_days_ago(days),
    )


def _agent_run(run_id: str, tenant: str, days: int, content: str) -> AgentRunRecord:
    return AgentRunRecord(
        id=run_id,
        agent="support",
        tenant_id=tenant,
        messages_json=[{"role": "user", "content": content}],
        output_text="ok",
        tool_calls_json=[],
        evaluators_json=[],
        created_at=_days_ago(days),
        expires_at=NOW + dt.timedelta(days=30),
    )


def _seed() -> None:
    with session_scope() as session:
        assert session is not None
        session.add_all(
            [
                _result("old", "acme", 100, {"invoice": "F-1"}),
                _result("new", "acme", 5, {"invoice": "F-2"}),
                _result("other", "globex", 100, {"invoice": "F-3"}),
                _agent_run("run-old", "acme", 100, "hello"),
            ]
        )


def test_purge_respects_keep_days_and_legal_hold(client: TestClient) -> None:
    _seed()
    put = client.put(
        "/v1/security/retention/rules",
        headers=OPERATOR,
        json={
            "tenant_id": "acme",
            "rules": [
                {"data_class": "extraction_results", "keep_days": 30},
                {"data_class": "agent_runs", "keep_days": 30, "legal_hold": True},
            ],
        },
    )
    assert put.status_code == 200, put.text
    rows = {c["name"]: c for c in put.json()["classes"]}
    assert rows["extraction_results"]["count"] == 2
    assert rows["extraction_results"]["oldest_age_days"] == 100

    preview = client.post(
        "/v1/security/retention/preview", headers=OPERATOR, json={"tenant_id": "acme"}
    ).json()
    by_class = {c["name"]: c for c in preview["classes"]}
    assert by_class["extraction_results"]["eligible"] == 1
    assert by_class["agent_runs"]["skipped"] == "legal_hold"
    assert by_class["usage_records"]["skipped"] == "keep_forever"

    purged = client.post(
        "/v1/security/retention/purge", headers=OPERATOR, json={"tenant_id": "acme"}
    ).json()
    assert purged["total_purged"] == 1

    with session_scope() as session:
        assert session is not None
        remaining = set(session.scalars(select(ExtractionRunResult.event_id)))
        assert remaining == {"new", "other"}  # globex's old row is not acme's to purge
        assert session.get(AgentRunRecord, "run-old") is not None  # under legal hold


def test_erasure_finds_and_removes_across_classes(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    blobs = default_blob_store()
    scan = blobs.put(name="a.pdf", content=b"%PDF-1.4 jane", media_type="application/pdf")
    with session_scope() as session:
        assert session is not None
        session.add_all(
            [
                _result("hit", "acme", 2, {"customer": {"email": "jane.doe@example.com"}}),
                _result("miss", "acme", 2, {"customer": {"email": "john@example.com"}}),
                _result("foreign", "globex", 2, {"customer": {"email": "jane.doe@example.com"}}),
                _agent_run("run-hit", "acme", 2, "call me on +33 6 12 34 56 78"),
                BatchRun(
                    event_id="batch-1",
                    channel="batch-1",
                    tenant_id="acme",
                    name="march invoices",
                    schema_name="invoice",
                    total_items=2,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                BatchItem(
                    run_event_id="batch-1",
                    position=0,
                    filename="a.pdf",
                    input_relkey=scan.relkey,
                    status="completed",
                    result_json={"phone": "0612345678", "total": "10.00"},
                ),
                BatchItem(
                    run_event_id="batch-1",
                    position=1,
                    filename="b.pdf",
                    status="completed",
                    result_json={"phone": "0699999999"},
                ),
            ]
        )

    caplog.set_level(logging.DEBUG)
    created = client.post(
        "/v1/security/erasure",
        headers=OPERATOR,
        json={
            "tenant_id": "acme",
            "identifiers": [{"kind": "email", "value": EMAIL}, {"kind": "phone", "value": PHONE}],
        },
    )
    assert created.status_code == 201, created.text
    request = created.json()
    assert request["status"] == "review"
    assert request["findings"]["extraction_results"]["count"] == 1
    assert request["findings"]["agent_runs"]["count"] == 1
    assert request["findings"]["batches"]["count"] == 1
    assert request["findings"]["batches"]["fields"] == ["result_json/phone"]

    executed = client.post(
        f"/v1/security/erasure/{request['id']}/execute?tenant_id=acme", headers=OPERATOR
    )
    assert executed.status_code == 200, executed.text
    assert executed.json()["certificate"]["total_erased"] == 3

    with session_scope() as session:
        assert session is not None
        assert set(session.scalars(select(ExtractionRunResult.event_id))) == {"miss", "foreign"}
        assert session.get(AgentRunRecord, "run-hit") is None
        items = session.scalars(select(BatchItem).order_by(BatchItem.position)).all()
        assert items[0].result_json == {"phone": "[ERASED]", "total": "10.00"}
        assert items[0].input_relkey is None
        assert items[1].result_json == {"phone": "0699999999"}

    assert not blobs.exists(scan.relkey)  # the input document goes with the redaction

    cert = client.get(
        f"/v1/security/erasure/{request['id']}/certificate?tenant_id=acme", headers=OPERATOR
    )
    assert cert.status_code == 200
    assert "attachment" in cert.headers["content-disposition"]
    assert len(cert.json()["sha256"]) == 64
    again = client.post(
        f"/v1/security/erasure/{request['id']}/execute?tenant_id=acme", headers=OPERATOR
    )
    assert again.status_code == 409

    # The identifiers never reach storage or logs, raw or normalized.
    secrets = {EMAIL, EMAIL.lower(), PHONE, "0612345678", "612345678"}
    with session_scope() as session:
        assert session is not None
        dumped = " ".join(
            str(row)
            for table in ("security_erasure_requests", "security_retention_rules")
            for row in session.execute(text(f"SELECT * FROM {table}")).all()  # noqa: S608
        )
    assert not any(s in dumped for s in secrets)
    assert not any(s in caplog.text for s in secrets)


def test_purging_extraction_results_never_orphans_a_review_task(client: TestClient) -> None:
    def audit(request_id: str) -> ExtractionAudit:
        return ExtractionAudit(
            request_id=request_id,
            tenant_id="acme",
            schema_name="invoice",
            model_profile="nuextract3",
            valid=1,
            latency_ms=10,
            result_json={"email": "jane.doe@example.com"},
            warnings_json=[],
            created_at=_days_ago(100),
        )

    with session_scope() as session:
        assert session is not None
        session.add_all([audit("req-reviewed"), audit("req-plain")])
        session.add(
            ReviewTask(
                source_request_id="req-reviewed",
                schema_name="invoice",
                model_profile="nuextract3",
                priority=1.0,
                priority_reasons_json=[],
                original_prediction_json={"email": "jane.doe@example.com"},
                latest_prediction_json={},
                created_at=_days_ago(100),
            )
        )
    client.put(
        "/v1/security/retention/rules",
        headers=OPERATOR,
        json={
            "tenant_id": "acme",
            "rules": [{"data_class": "extraction_results", "keep_days": 30}],
        },
    )
    purged = client.post(
        "/v1/security/retention/purge", headers=OPERATOR, json={"tenant_id": "acme"}
    ).json()
    assert purged["total_purged"] == 1  # req-plain only; req-reviewed still backs a task

    found = client.post(
        "/v1/security/erasure",
        headers=OPERATOR,
        json={"tenant_id": "acme", "identifiers": [{"kind": "email", "value": EMAIL}]},
    ).json()
    assert found["findings"]["review_tasks"]["count"] == 1
    assert found["findings"]["extraction_results"]["count"] == 1


def test_writes_require_an_operator_key(client: TestClient) -> None:
    user = {"X-API-Key": mint("alice@cynov.com")}
    denied = client.put(
        "/v1/security/retention/rules",
        headers=user,
        json={"rules": [{"data_class": "agent_runs", "keep_days": 1}]},
    )
    assert denied.status_code == 403
    assert client.post("/v1/security/retention/purge", headers=user, json={}).status_code == 403
    assert client.get("/v1/security/retention/rules", headers=user).status_code == 200


def test_matcher_normalizes_phones_emails_and_names() -> None:
    matcher = SubjectMatcher(
        (
            ("phone", normalize("phone", "+33 6 12 34 56 78")),
            ("name", normalize("name", "Hélène Dupont")),
            ("customer_id", normalize("customer_id", "CUST-0042")),
        )
    )
    assert matcher.matches("tel: 06.12.34.56.78")
    assert matcher.matches("06 12 34 56 78 - 75001 Paris")
    assert matcher.matches("Client: DUPONT Helene")
    assert matcher.matches("ref cust-0042, paid")
    assert not matcher.matches("ref CUST-00421")
    assert not matcher.matches("Hélène Dupontel")
    assert matcher.match_paths({"a": [1, {"b": "cust-0042"}]}, "result") == ["result/a/1/b"]

    email = SubjectMatcher((("email", normalize("email", "Jane.Doe@Example.com")),))
    assert email.matches("write to jane.doe@example.com.")
    assert email.matches("to=Jane.Doe@example.com;cc")
    assert not email.matches("xjane.doe@example.com")
    assert not email.matches("jane.doe@example.com.au")


def _audit(request_id: str, days: int, result: dict[str, Any]) -> ExtractionAudit:
    return ExtractionAudit(
        request_id=request_id,
        tenant_id="acme",
        schema_name="invoice",
        model_profile="nuextract3",
        valid=1,
        latency_ms=10,
        result_json=result,
        warnings_json=[],
        created_at=_days_ago(days),
    )


def _task(source: str, days: int, prediction: dict[str, Any]) -> ReviewTask:
    return ReviewTask(
        source_request_id=source,
        schema_name="invoice",
        model_profile="nuextract3",
        priority=1.0,
        priority_reasons_json=[],
        original_prediction_json=prediction,
        latest_prediction_json={},
        created_at=_days_ago(days),
    )


def test_erasure_keeps_a_held_review_task_and_its_source(client: TestClient) -> None:
    with session_scope() as session:
        assert session is not None
        session.add(_audit("req-held", 2, {"email": "jane.doe@example.com"}))
        session.add(_task("req-held", 2, {"email": "jane.doe@example.com"}))
    client.put(
        "/v1/security/retention/rules",
        headers=OPERATOR,
        json={
            "tenant_id": "acme",
            "rules": [{"data_class": "review_tasks", "keep_days": None, "legal_hold": True}],
        },
    )
    request = client.post(
        "/v1/security/erasure",
        headers=OPERATOR,
        json={"tenant_id": "acme", "identifiers": [{"kind": "email", "value": EMAIL}]},
    ).json()
    executed = client.post(
        f"/v1/security/erasure/{request['id']}/execute?tenant_id=acme", headers=OPERATOR
    )
    assert executed.status_code == 200, executed.text

    with session_scope() as session:
        assert session is not None
        assert session.scalar(select(ReviewTask.id)) is not None
        assert session.scalar(select(ExtractionAudit.id)) is not None
    retained = executed.json()["certificate"]["retained_under_legal_hold"]
    assert set(retained) == {"review_tasks", "extraction_results"}


def test_purge_preview_counts_rows_freed_by_earlier_classes(client: TestClient) -> None:
    with session_scope() as session:
        assert session is not None
        session.add(_audit("req-old", 100, {"invoice": "F-1"}))
        session.add(_task("req-old", 100, {"invoice": "F-1"}))
    client.put(
        "/v1/security/retention/rules",
        headers=OPERATOR,
        json={
            "tenant_id": "acme",
            "rules": [
                {"data_class": "review_tasks", "keep_days": 30},
                {"data_class": "extraction_results", "keep_days": 30},
            ],
        },
    )
    body = {"tenant_id": "acme"}
    preview = client.post("/v1/security/retention/preview", headers=OPERATOR, json=body).json()
    purged = client.post("/v1/security/retention/purge", headers=OPERATOR, json=body).json()
    assert purged["total_purged"] == 2
    assert preview["total_eligible"] == purged["total_purged"]


def test_execute_claims_the_request_atomically(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.orm.attributes import set_committed_value

    from docie_bench.platform.security import erasure, retention_store

    with session_scope() as session:
        assert session is not None
        session.add(_result("hit", "acme", 2, {"email": "jane.doe@example.com"}))
    request = client.post(
        "/v1/security/erasure",
        headers=OPERATOR,
        json={"tenant_id": "acme", "identifiers": [{"kind": "email", "value": EMAIL}]},
    ).json()
    # Another execution claimed it after this one read the row.
    with session_scope() as session:
        assert session is not None
        session.get(retention_store.ErasureRequest, request["id"]).status = "executing"
    original = erasure._get

    def stale_get(session: Any, request_id: str, tenant: str) -> Any:
        row = original(session, request_id, tenant)
        set_committed_value(row, "status", "review")
        return row

    monkeypatch.setattr(erasure, "_get", stale_get)
    executed = client.post(
        f"/v1/security/erasure/{request['id']}/execute?tenant_id=acme", headers=OPERATOR
    )
    assert executed.status_code == 409
    with session_scope() as session:
        assert session is not None
        assert session.get(ExtractionRunResult, "hit") is not None


def test_a_truncated_search_never_completes_the_request(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docie_bench.platform.security import retention

    monkeypatch.setattr(retention, "MAX_REFS_PER_CLASS", 1)
    with session_scope() as session:
        assert session is not None
        session.add_all(
            [
                _result("hit-1", "acme", 2, {"email": "jane.doe@example.com"}),
                _result("hit-2", "acme", 2, {"email": "jane.doe@example.com"}),
            ]
        )
    request = client.post(
        "/v1/security/erasure",
        headers=OPERATOR,
        json={"tenant_id": "acme", "identifiers": [{"kind": "email", "value": EMAIL}]},
    ).json()
    assert request["findings"]["extraction_results"]["truncated"] is True
    executed = client.post(
        f"/v1/security/erasure/{request['id']}/execute?tenant_id=acme", headers=OPERATOR
    ).json()
    assert executed["status"] == "incomplete"
    assert executed["certificate"]["incomplete_search"] == ["extraction_results"]
