from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docie_bench import api
from docie_bench.platform.workflows import schedule_store, scheduler, schedules_api
from docie_bench.platform.workflows.cron import CronError, describe, parse_cron
from docie_bench.storage.db import dispose_engine, init_engine

UTC = dt.UTC


def _utc(y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> dt.datetime:
    return dt.datetime(y, mo, d, h, mi, s, tzinfo=UTC)


# ---------------------------------------------------------------- cron


@pytest.mark.parametrize(
    ("expr", "after", "expected"),
    [
        (
            "*/20 9-10 * * *",
            _utc(2026, 1, 5, 9, 45),
            [_utc(2026, 1, 5, 10), _utc(2026, 1, 5, 10, 20)],
        ),
        ("0 8 * * mon-fri", _utc(2026, 1, 2, 9), [_utc(2026, 1, 5, 8), _utc(2026, 1, 6, 8)]),
        ("0 0 1,15 * *", _utc(2026, 1, 1, 0, 0), [_utc(2026, 1, 15), _utc(2026, 2, 1)]),
        ("0 12 * * 7", _utc(2026, 1, 1), [_utc(2026, 1, 4, 12), _utc(2026, 1, 11, 12)]),
        # Vixie OR: day 13 OR any Friday.
        ("0 0 13 * fri", _utc(2026, 2, 1), [_utc(2026, 2, 6), _utc(2026, 2, 13)]),
        ("@monthly", _utc(2026, 1, 31, 23, 59), [_utc(2026, 2, 1), _utc(2026, 3, 1)]),
        ("0 0 29 feb *", _utc(2026, 1, 1), [_utc(2028, 2, 29), _utc(2032, 2, 29)]),
    ],
)
def test_next_fire_times(expr: str, after: dt.datetime, expected: list[dt.datetime]) -> None:
    assert parse_cron(expr).next_n(after, 2) == expected


def test_dst_gap_shifts_and_fall_back_fires_once() -> None:
    ny = "America/New_York"
    # 2026-03-08 02:30 does not exist in New York: fires at 03:30 EDT (07:30Z).
    daily = parse_cron("30 2 * * *")
    expected = [_utc(2026, 3, 8, 7, 30), _utc(2026, 3, 9, 6, 30)]
    assert daily.next_n(_utc(2026, 3, 7, 12), 2, ny) == expected
    # 2026-11-01 01:30 happens twice: a daily schedule fires on the first one only...
    nightly = parse_cron("30 1 * * *")
    expected = [_utc(2026, 11, 1, 5, 30), _utc(2026, 11, 2, 6, 30)]
    assert nightly.next_n(_utc(2026, 10, 31, 12), 2, ny) == expected
    # ...while an every-30-minutes schedule keeps firing through the repeated hour.
    frequent = parse_cron("*/30 * * * *")
    got = frequent.next_n(_utc(2026, 11, 1, 4, 45), 5, ny)
    assert got == [_utc(2026, 11, 1, 5, 0) + dt.timedelta(minutes=30 * i) for i in range(5)]


@pytest.mark.parametrize(
    "bad", ["* * * *", "60 * * * *", "0 0 30 2 *", "*/0 * * * *", "5-1 * * * *", "0 0 * * funday"]
)
def test_invalid_expressions_are_rejected(bad: str) -> None:
    with pytest.raises(CronError):
        parse_cron(bad)


@pytest.mark.parametrize(
    ("expr", "text"),
    [
        ("0 8 * * 1-5", "every weekday at 08:00"),
        ("*/15 * * * *", "every 15 minutes"),
        ("0 * * * *", "every hour at :00"),
        ("0 9 1 * *", "on the 1st of the month at 09:00"),
        ("30 7 * * sat,sun", "every weekend day at 07:30"),
        ("0 8 1,15 * mon", "on the 1st and 15th of the month or every Monday at 08:00"),
        ("0 8 */15 * mon", "every Monday that is the 1st, 16th and 31st of the month at 08:00"),
    ],
)
def test_describe(expr: str, text: str) -> None:
    assert describe(parse_cron(expr)) == text


# ---------------------------------------------------------------- store / tick


class _FakeInngest:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[Any] = []
        self.fail = fail

    async def send(self, event: Any) -> list[str]:
        if self.fail:
            raise ConnectionError("inngest down")
        self.sent.append(event)
        return [f"evt-{len(self.sent)}"]


@pytest.fixture
def db(tmp_path: Path) -> Iterator[None]:
    init_engine(f"sqlite:///{tmp_path / 'schedules.db'}")
    yield
    dispose_engine()


def _make(next_fire_at: dt.datetime, **over: Any) -> dict[str, Any]:
    fields = {
        "name": "Nightly invoices",
        "workflow": "invoice-intake",
        "cron": "0 8 * * *",
        "timezone": "UTC",
        "input_json": {"folder": "inbox"},
        "enabled": True,
        "next_fire_at": next_fire_at,
        **over,
    }
    return dict(schedule_store.create_schedule("tenant-a", fields))


def test_due_schedule_fires_once_and_advances(db: None) -> None:
    row = _make(_utc(2026, 6, 1, 8, 0))
    _make(_utc(2026, 6, 1, 8, 0), enabled=False, name="paused")
    _make(_utc(2026, 6, 2, 8, 0), name="tomorrow")
    fake: Any = _FakeInngest()
    now = _utc(2026, 6, 1, 8, 0, 20)

    assert asyncio.run(scheduler.tick(now, fake)) == {"fired": 1, "skipped": 0, "failed": 0}
    # A second tick in the same minute (or an overlapping worker) is a no-op.
    assert asyncio.run(scheduler.tick(now, fake)) == {"fired": 0, "skipped": 0, "failed": 0}

    (event,) = fake.sent
    assert event.name == "workflows/run.requested"
    assert event.id == f"workflow-schedule-{row['id']}-20260601T0800Z"
    assert event.data["trigger"] == "schedule"
    assert event.data["schedule_id"] == row["id"]
    assert event.data["input"] == {"folder": "inbox"}
    assert event.data["tenant_id"] == "tenant-a"
    after = schedule_store.get_schedule("tenant-a", row["id"])
    assert after["next_fire_at"].startswith("2026-06-02T08:00")
    assert after["last_run_id"] == "evt-1"


def test_stale_claim_is_skipped_and_failed_send_stays_due(db: None) -> None:
    row = _make(_utc(2026, 6, 1, 8, 0))
    due = schedule_store.due_rows(_utc(2026, 6, 1, 8, 1))
    # Another tick already claimed the slot: this one must not fire it again.
    assert schedule_store.claim_slot(row["id"], _utc(2026, 6, 1, 8, 0), _utc(2026, 6, 2, 8, 0))
    fake: Any = _FakeInngest()
    assert asyncio.run(scheduler.fire(due[0], _utc(2026, 6, 1, 8, 1), fake)) == "skipped"
    assert fake.sent == []

    other = _make(_utc(2026, 6, 1, 9, 0))
    down: Any = _FakeInngest(fail=True)
    assert asyncio.run(scheduler.tick(_utc(2026, 6, 1, 9, 0), down))["failed"] == 1
    kept = schedule_store.get_schedule("tenant-a", other["id"])
    assert kept["next_fire_at"].startswith("2026-06-01T09:00")
    assert "inngest down" in kept["last_error"]


def test_cancelled_mid_send_leaves_slot_due_and_resend_reuses_event_id(db: None) -> None:
    row = _make(_utc(2026, 6, 1, 8, 0))
    now = _utc(2026, 6, 1, 8, 0, 20)

    class _Cancelled(_FakeInngest):
        async def send(self, event: Any) -> list[str]:
            self.sent.append(event)  # delivered, but the worker dies before it returns
            raise asyncio.CancelledError

    dying: Any = _Cancelled()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scheduler.fire(schedule_store.due_rows(now)[0], now, dying))
    kept = schedule_store.get_schedule("tenant-a", row["id"])
    assert kept["next_fire_at"].startswith("2026-06-01T08:00")

    fake: Any = _FakeInngest()
    assert asyncio.run(scheduler.tick(now, fake))["fired"] == 1
    assert fake.sent[0].id == dying.sent[0].id


# ---------------------------------------------------------------- API


@pytest.fixture
def client(db: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    sent: list[Any] = []

    async def fake_send(_client: Any, event: Any) -> list[str]:
        sent.append(event)
        return ["evt-manual"]

    monkeypatch.setattr(schedules_api, "send_or_503", fake_send)
    c = TestClient(api.app)
    c.sent = sent  # type: ignore[attr-defined]
    return c


def test_schedule_crud_preview_and_trigger(client: Any) -> None:
    body = {
        "name": "Weekday intake",
        "workflow": "invoice-intake",
        "cron": "0 8 * * 1-5",
        "timezone": "Europe/Paris",
    }
    created = client.post("/v1/workflows/schedules", json=body)
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    assert created.json()["description"] == "every weekday at 08:00"
    assert created.json()["next_fire_at"]

    assert [s["id"] for s in client.get("/v1/workflows/schedules").json()] == [sid]

    paused = client.put(f"/v1/workflows/schedules/{sid}", json={"enabled": False}).json()
    assert paused["enabled"] is False
    assert paused["next_fire_at"] is None
    resumed = client.put(f"/v1/workflows/schedules/{sid}", json={"enabled": True}).json()
    assert resumed["next_fire_at"]

    fired = client.post(f"/v1/workflows/schedules/{sid}/trigger")
    assert fired.json()["event_ids"] == ["evt-manual"]
    assert client.sent[0].data["trigger"] == "manual"
    assert client.get(f"/v1/workflows/schedules/{sid}").json()["last_run_id"] == "evt-manual"

    assert client.delete(f"/v1/workflows/schedules/{sid}").status_code == 204
    assert client.get(f"/v1/workflows/schedules/{sid}").status_code == 404


def test_invalid_input_and_preview(client: Any) -> None:
    bad = {"name": "x", "workflow": "invoice-intake", "cron": "61 * * * *"}
    assert client.post("/v1/workflows/schedules", json=bad).status_code == 422
    bad_zone = {**bad, "cron": "0 8 * * *", "timezone": "Mars/Olympus"}
    assert client.post("/v1/workflows/schedules", json=bad_zone).status_code == 422

    preview = client.get("/v1/workflows/schedules/preview", params={"cron": "0 * * * *"}).json()
    assert preview["description"] == "every hour at :00"
    times = [dt.datetime.fromisoformat(t) for t in preview["next_fire_times"]]
    assert len(times) == 5
    assert all(b - a == dt.timedelta(hours=1) for a, b in zip(times, times[1:], strict=False))
    assert client.get("/v1/workflows/schedules/preview", params={"cron": "nope"}).status_code == 422
