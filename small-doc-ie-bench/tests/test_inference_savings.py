"""Savings dashboard: pricing math, estimation, tenant scoping, price book round trip, CSV."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import docie_bench.api as api
from docie_bench.platform.inference.pricing import default_price_book
from docie_bench.platform.inference.savings import UsageRow, compute_savings
from docie_bench.storage.db import dispose_engine, init_engine, session_scope
from docie_bench.studio.models import UsageRecord, utcnow

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
HEADERS_A = {"X-API-Key": "key-a"}
HEADERS_B = {"X-API-Key": "key-b"}


def _row(
    deployment: str, surface: str, prompt: int | None, completion: int | None, **kw
) -> UsageRow:
    return UsageRow(
        deployment=deployment,
        surface=surface,
        api_key_id=kw.get("api_key_id"),
        prompt_tokens=prompt,
        completion_tokens=completion,
        created_at=kw.get("created_at", dt.datetime(2026, 12, 1, 12, tzinfo=dt.UTC)),
    )


def test_compute_savings_prices_estimates_and_prorates() -> None:
    book = default_price_book()
    book.self_hosted.server_month = 73.0
    book.self_hosted.nodes = 2
    rows = [
        _row("lfm2.5-350m", "chat", 1_000_000, 1_000_000),
        _row("lfm2.5-350m", "chat", None, None),  # streamed: priced at the deployment mean
        _row("gliner-multi-pii", "rerank", None, None),  # rerank unpriced by default
    ]
    report = compute_savings(rows, book, window_hours=730, group_by="model")
    chat = next(g for g in report["groups"] if g["key"] == "lfm2.5-350m")
    # gpt-5.4-mini: (0.75 + 4.50) USD per 1M in+out, twice, converted at 1.082 USD/EUR.
    assert chat["frontier_cost"] == pytest.approx(2 * 5.25 / 1.082, rel=1e-6)
    assert chat["estimated_requests"] == 1
    rerank = next(g for g in report["groups"] if g["key"] == "gliner-multi-pii")
    assert rerank["unpriced_requests"] == 1
    assert rerank["frontier_cost"] == 0
    totals = report["totals"]
    assert totals["self_hosted_cost"] == pytest.approx(146.0)
    assert totals["savings"] == pytest.approx(2 * 5.25 / 1.082 - 146.0, rel=1e-6)
    assert totals["monthly_savings"] == pytest.approx(totals["savings"], abs=0.01)
    assert sum(g["self_hosted_cost"] for g in report["groups"]) == pytest.approx(146.0)


def test_unmeasured_rows_fall_back_to_surface_mean_or_stay_unpriced() -> None:
    book = default_price_book()
    rows = [
        _row("nuextract3", "chat", 2000, 100),
        _row("lfm2.5-350m", "chat", None, None),  # no own measurements -> chat-wide mean
        _row("lfm2.5-350m", "decide", None, None),  # nothing measured for decide -> unpriced
    ]
    report = compute_savings(rows, book, window_hours=24, group_by="model")
    lfm = next(g for g in report["groups"] if g["key"] == "lfm2.5-350m")
    assert lfm["prompt_tokens"] == 2000
    assert lfm["estimated_requests"] == 1
    assert lfm["unpriced_requests"] == 1


def test_compute_savings_groups_by_key_and_day() -> None:
    book = default_price_book()
    rows = [
        _row("nuextract3", "extract", 100, 10, api_key_id="k1"),
        _row("nuextract3", "extract", 100, 10, created_at=dt.datetime(2026, 12, 2, 1)),
    ]
    by_key = compute_savings(
        rows, book, window_hours=24, group_by="key", key_labels={"k1": "billing"}
    )
    assert {g["label"] for g in by_key["groups"]} == {"billing", "unattributed"}
    by_day = compute_savings(rows, book, window_hours=24, group_by="day")
    assert [g["key"] for g in by_day["groups"]] == ["2026-12-01", "2026-12-02"]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    init_engine(f"sqlite:///{tmp_path / 'savings.db'}")
    yield TestClient(api.app)
    dispose_engine()


def _insert(tenant_id: str, *, status: str = "ok") -> None:
    with session_scope() as session:
        assert session is not None
        session.add(
            UsageRecord(
                deployment="lfm2.5-350m",
                surface="chat",
                tenant_id=tenant_id,
                status=status,
                prompt_tokens=1000,
                completion_tokens=500,
                latency_ms=120,
                created_at=utcnow(),
            )
        )


def test_savings_route_is_tenant_scoped_and_skips_errors(client: TestClient) -> None:
    _insert(TENANT_A)
    _insert(TENANT_A, status="error")
    _insert(TENANT_B)

    book = client.get("/v1/inference/pricing", headers=HEADERS_A).json()
    assert book["persisted"] is False
    edited = book["book"]
    edited["prices"][1]["input_usd"] = 1.082 * 1000  # gpt-5.4-mini -> 1000 EUR / 1M input
    edited["prices"][1]["output_usd"] = 0
    assert client.put("/v1/inference/pricing", json=edited, headers=HEADERS_A).status_code == 200

    a = client.get("/v1/inference/savings?window=24h", headers=HEADERS_A).json()
    assert a["totals"]["requests"] == 1
    assert a["totals"]["frontier_cost"] == pytest.approx(1.0)

    b_book = client.get("/v1/inference/pricing", headers=HEADERS_B).json()
    assert b_book["persisted"] is False
    b = client.get("/v1/inference/savings?window=24h", headers=HEADERS_B).json()
    assert b["totals"]["requests"] == 1
    expected = (1000 * 0.75 + 500 * 4.5) / 1e6 / 1.082
    assert b["totals"]["frontier_cost"] == pytest.approx(expected, abs=1e-6)

    csv_text = client.get("/v1/inference/savings/report.csv?window=24h", headers=HEADERS_A).text
    assert csv_text.splitlines()[0].startswith("key,label,requests")
    assert csv_text.splitlines()[-1].startswith("TOTAL")


def test_pricing_put_rejects_unknown_reference_and_bad_window(client: TestClient) -> None:
    book = client.get("/v1/inference/pricing", headers=HEADERS_A).json()["book"]
    book["surface_map"]["chat"] = "does-not-exist"
    assert client.put("/v1/inference/pricing", json=book, headers=HEADERS_A).status_code == 422
    assert client.get("/v1/inference/savings?window=1y", headers=HEADERS_A).status_code == 400
    assert client.get("/v1/inference/savings?group_by=color", headers=HEADERS_A).status_code == 400
