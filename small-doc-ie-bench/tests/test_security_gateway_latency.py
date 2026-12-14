"""Privacy gateway latency: per-request timings and the context-length benchmark.

Every duration comes from a fake clock that the fake detector, guardrails and
provider advance by known amounts; nothing here measures this machine.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from docie_bench.platform.security import (
    detection,
    gateway,
    gateway_api,
    gateway_benchmark,
    gateway_egress,
)
from docie_bench.platform.security import gateway_benchmark_store as store
from docie_bench.platform.security.gateway import GatewayOptions
from docie_bench.platform.security.gateway_benchmark import BenchmarkParams, Configuration
from docie_bench.security import TenantContext, get_quota_manager
from docie_bench.settings import get_settings
from docie_bench.storage.db import dispose_engine, init_engine

ACME = {"X-API-Key": "k-acme"}
EMAIL = "jane.doe@acme.fr"
CHAT = "/v1/security/gateway/frontier/chat/completions"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture
def clock() -> Iterator[Clock]:
    fake = Clock()
    gateway.configure_clock(fake)
    yield fake
    gateway.configure_clock(None)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    monkeypatch.setattr(
        gateway_egress, "resolve", lambda host: [ipaddress.ip_address("93.184.216.34")]
    )
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("API_KEYS", "k-acme:acme")
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    init_engine(f"sqlite:///{tmp_path / 'gateway.db'}")
    from docie_bench.api import app

    with TestClient(app) as test_client:
        yield test_client
    gateway.configure_http_transport(None)
    dispose_engine()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()


def _upstream(client: TestClient) -> None:
    body = {
        "name": "frontier",
        "kind": "openai",
        "api_key": "sk-live-secret-1234",
        "default_model": "gpt-4.1-mini",
    }
    assert client.post("/v1/security/gateway/upstreams", headers=ACME, json=body).status_code == 201


def _fake_modules(clock: Clock, audited: list[dict[str, Any]]) -> dict[str, Any]:
    """Detection costs 10 ms per call, guardrails 4 ms; the audit store accepts overhead_ms."""

    class Detection:
        class DetectionError(Exception):
            message = "down"

        @staticmethod
        async def detect_async(text: str, **_: Any) -> list[Any]:
            clock.advance(0.010)
            start = text.find(EMAIL)
            fields = {"type": "EMAIL", "text": EMAIL, "start": start, "end": start + len(EMAIL)}
            return [type("Span", (), fields)] if start >= 0 else []

    class Guardrails:
        CHECK_IDS = ("prompt_injection", "jailbreak", "secrets")

        @staticmethod
        def heuristic_checks(
            text: str, checks: list[str], *, denylist: list[str]
        ) -> dict[str, Any]:
            clock.advance(0.004)
            return {c: type("Result", (), {"verdict": "allow"})() for c in checks}

        @staticmethod
        def apply_thresholds(results: dict[str, Any], thresholds: Any) -> str:
            return "allow"

    class AuditStore:
        @staticmethod
        def record_event(*, overhead_ms: int | None = None, **fields: Any) -> bool:
            audited.append({"overhead_ms": overhead_ms, **fields})
            return True

    return {
        "docie_bench.platform.security.detection": Detection,
        "docie_bench.platform.security.guardrails": Guardrails,
        "docie_bench.platform.security.audit_store": AuditStore,
    }


def test_response_reports_each_phase_and_overhead_excludes_the_provider(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    audited: list[dict[str, Any]] = []
    fakes = _fake_modules(clock, audited)
    monkeypatch.setattr(gateway, "_optional", lambda name: fakes.get(name))
    restore = gateway.restore_completion

    def slow_restore(completion: dict[str, Any], placeholders: dict[str, str]) -> None:
        clock.advance(0.002)
        restore(completion, placeholders)

    monkeypatch.setattr(gateway, "restore_completion", slow_restore)
    _upstream(client)

    def provider(request: httpx.Request) -> httpx.Response:
        clock.advance(0.5)
        content = json.loads(request.content)["messages"][-1]["content"]
        message = {"role": "assistant", "content": content}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    gateway.configure_http_transport(httpx.MockTransport(provider))
    prompt = f"Mail {EMAIL}"
    response = client.post(
        CHAT,
        headers=ACME,
        json={
            "messages": [{"role": "user", "content": prompt}],
            "adbi": {"guardrails": {"checks": ["prompt_injection"]}},
        },
    )

    assert response.status_code == 200, response.text
    timing = response.json()["adbi_gateway"]["timing_ms"]
    assert timing == {
        "mask": pytest.approx(10.0),
        "guardrails": pytest.approx(4.0),
        "policy": 0.0,
        "restore": pytest.approx(2.0),
        "other": pytest.approx(0.0, abs=1e-6),
        "overhead": pytest.approx(16.0),
        "upstream": pytest.approx(500.0),
        "upstream_ttfb": pytest.approx(500.0),
        "total": pytest.approx(516.0),
        "input_chars": len(prompt),
        "input_tokens_estimate": len(prompt) // 4,
    }
    assert timing["overhead"] == pytest.approx(
        timing["mask"] + timing["guardrails"] + timing["restore"]
    )
    assert EMAIL not in json.dumps(timing)
    assert float(response.headers["x-adbi-gateway-overhead-ms"]) == pytest.approx(16.0)
    server_timing = response.headers["server-timing"]
    for phase in ("mask;dur=10.0", "guardrails;dur=4.0", "restore;dur=2.0", "upstream;dur=500.0"):
        assert phase in server_timing
    assert audited[-1]["overhead_ms"] == 16
    assert audited[-1]["latency_ms"] == 516


class _TimedStream(httpx.AsyncByteStream):
    """SSE body whose every event takes the provider 100 ms."""

    def __init__(self, events: list[bytes], clock: Clock) -> None:
        self._events = events
        self._clock = clock

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self._events:
            self._clock.advance(0.1)
            yield event


def test_stream_sends_pre_provider_overhead_in_headers_and_final_timings_last(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = _fake_modules(clock, [])
    monkeypatch.setattr(gateway, "_optional", lambda name: fakes.get(name))
    feed = gateway.StreamRestorer.feed

    def slow_feed(self: gateway.StreamRestorer, delta: str) -> str:
        clock.advance(0.001)
        return feed(self, delta)

    monkeypatch.setattr(gateway.StreamRestorer, "feed", slow_feed)
    _upstream(client)
    base = {"id": "c1", "object": "chat.completion.chunk"}
    deltas: list[dict[str, Any]] = [{"content": "Hi [EMA"}, {"content": "IL_1]"}]
    events = [
        f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': d}]})}\n\n" for d in deltas
    ]
    events.append("data: [DONE]\n\n")

    def provider(request: httpx.Request) -> httpx.Response:
        clock.advance(0.3)
        return httpx.Response(200, stream=_TimedStream([e.encode() for e in events], clock))

    gateway.configure_http_transport(httpx.MockTransport(provider))
    with client.stream(
        "POST",
        CHAT,
        headers=ACME,
        json={"stream": True, "messages": [{"role": "user", "content": f"Mail {EMAIL}"}]},
    ) as response:
        assert response.status_code == 200
        assert float(response.headers["x-adbi-gateway-overhead-ms"]) == pytest.approx(10.0)
        assert "upstream-ttfb;dur=300.0" in response.headers["server-timing"]
        lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]

    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    text = "".join(c["delta"].get("content") or "" for chunk in chunks for c in chunk["choices"])
    assert text == f"Hi {EMAIL}"
    assert "timing_ms" not in chunks[0]["adbi_gateway"]
    last = chunks[-1]
    assert last["choices"] == [{"index": 0, "delta": {}, "finish_reason": None}]
    assert last["id"] == "c1"
    assert last["adbi_gateway"]["masked_counts"] == {"EMAIL": 1}
    timing = last["adbi_gateway"]["timing_ms"]
    assert timing["mask"] == pytest.approx(10.0)
    assert timing["restore"] == pytest.approx(2.0)
    assert timing["upstream_ttfb"] == pytest.approx(300.0)
    assert timing["upstream"] == pytest.approx(600.0)
    assert timing["overhead"] == pytest.approx(12.0)
    assert timing["total"] == pytest.approx(612.0)
    assert timing["downstream"] == pytest.approx(0.0, abs=1e-6)


def test_stream_upstream_is_only_provider_waits_not_gateway_work_or_a_slow_reader(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider: 300 ms to first byte + 3 reads of 100 ms. Gateway: 5 ms to
    serialize each frame, 1 ms per restore. Reader: 50 ms to take each frame."""
    feed = gateway.StreamRestorer.feed
    sse = gateway._sse

    def slow_feed(self: gateway.StreamRestorer, delta: str) -> str:
        clock.advance(0.001)
        return feed(self, delta)

    def slow_sse(payload: dict[str, Any]) -> bytes:
        clock.advance(0.005)
        return sse(payload)

    monkeypatch.setattr(gateway.StreamRestorer, "feed", slow_feed)
    monkeypatch.setattr(gateway, "_sse", slow_sse)
    base = {"id": "c1", "object": "chat.completion.chunk"}
    events = [
        f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'content': text}}]})}\n\n"
        for text in ("Hi [EMA", "IL_1]")
    ]
    events.append("data: [DONE]\n\n")

    def provider(request: httpx.Request) -> httpx.Response:
        clock.advance(0.3)
        return httpx.Response(200, stream=_TimedStream([e.encode() for e in events], clock))

    upstream = gateway.Upstream("frontier", "openai", "https://llm.example.com/v1", "sk-test")
    outbound = gateway.build_outbound(upstream, {"model": "gpt-4.1-mini", "stream": True})

    async def consume() -> tuple[gateway.Timing, list[bytes]]:
        timing = gateway.Timing()
        client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
        response = await gateway.open_stream(upstream, outbound, client=client, timing=timing)
        frames: list[bytes] = []
        async for frame in gateway.restored_stream(
            upstream,
            response,
            client=client,
            model="gpt-4.1-mini",
            placeholders={"[EMAIL_1]": EMAIL},
            extension={},
            timing=timing,
        ):
            frames.append(frame)
            clock.advance(0.05)
        return timing, frames

    timing, frames = asyncio.run(consume())

    assert frames[-1] == b"data: [DONE]\n\n"
    reported = json.loads(frames[-2][6:])["adbi_gateway"]["timing_ms"]
    assert reported["upstream_ttfb"] == pytest.approx(300.0)
    assert reported["upstream"] == pytest.approx(600.0)
    assert reported["downstream"] == pytest.approx(100.0)
    assert reported["restore"] == pytest.approx(2.0)
    assert reported["other"] == pytest.approx(10.0)
    assert reported["overhead"] == pytest.approx(12.0)
    assert reported["total"] == pytest.approx(712.0)
    assert timing.overhead() == pytest.approx(0.012)


# --- benchmark ---------------------------------------------------------------


def _detector(clock: Clock, seconds_per_1k_tokens: float) -> Any:
    """Analyzer factory whose cost is exactly linear in the text length."""

    def factory(options: GatewayOptions) -> Any:
        async def analyze(text: str) -> list[Any]:
            clock.advance(len(text) / 4 / 1000 * seconds_per_1k_tokens)
            return []

        return analyze

    return factory


def _no_network(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    async def send(self: httpx.AsyncClient, request: httpx.Request, **_: Any) -> httpx.Response:
        requests.append(request)
        raise AssertionError(f"the benchmark made an HTTP call to {request.url}")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    gateway.configure_http_transport(httpx.MockTransport(provider))
    return requests


def _rows(result: dict[str, Any], config_id: str) -> list[dict[str, Any]]:
    config = next(c for c in result["configurations"] if c["id"] == config_id)
    rows: list[dict[str, Any]] = config["results"]
    return rows


def test_benchmark_table_and_fit_with_a_linear_fake_detector(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _no_network(monkeypatch)

    def guardrails(text: str, options: Any) -> dict[str, Any]:
        clock.advance(0.003)
        return {"verdict": "allow"}

    monkeypatch.setattr(gateway, "run_guardrails", guardrails)

    async def classify(text: str, model: str) -> None:
        clock.advance(0.020)

    configs = gateway_benchmark.configurations(classifiers=["prompt-guard-2-22m"])
    result = asyncio.run(
        gateway_benchmark.run_benchmark(
            BenchmarkParams(sizes=[1000, 4000, 64000], repetitions=3, warmup=1),
            configs=configs,
            analyzer_factory=_detector(clock, 0.001),
            classify=classify,
        )
    )

    assert requests == []
    assert [c["id"] for c in result["configurations"]] == [
        "rules|off",
        "rules|heuristics",
        "rules|classifier:prompt-guard-2-22m",
    ]
    rules = _rows(result, "rules|off")
    assert [(r["tokens"], r["chars"]) for r in rules] == [
        (1000, 4000),
        (4000, 16000),
        (64000, 256000),
    ]
    assert [r["p50_ms"] for r in rules] == pytest.approx([1.0, 4.0, 64.0])
    assert [r["p95_ms"] for r in rules] == pytest.approx([1.0, 4.0, 64.0])
    assert all(r["ms_per_1k_tokens"] == pytest.approx(1.0) for r in rules)
    assert rules[1]["tokens_per_second"] == 1_000_000
    assert rules[1]["repetitions"] == 3
    assert rules[1]["phases_ms"] == {"guardrails": 0.0, "mask": pytest.approx(4.0), "restore": 0.0}
    assert rules[2]["messages"] > rules[0]["messages"]

    fits = {c["id"]: c["fit"] for c in result["configurations"]}
    assert fits["rules|off"]["p50"] == pytest.approx(
        {"intercept_ms": 0.0, "slope_ms_per_1k": 1.0}, abs=1e-3
    )
    assert fits["rules|heuristics"]["p95"] == pytest.approx(
        {"intercept_ms": 3.0, "slope_ms_per_1k": 1.0}, abs=1e-3
    )
    assert fits["rules|off"]["max_tokens"] == 64000

    # 64k tokens is above the classifier's 200,000 character limit.
    classifier = _rows(result, "rules|classifier:prompt-guard-2-22m")
    assert [r["status"] for r in classifier] == ["measured", "measured", "not_measured"]
    assert classifier[0]["p50_ms"] == pytest.approx(21.0)
    assert "limit" in classifier[2]["reason"]
    assert result["configurations"][2]["applies_to_chat"] is False
    assert result["budget_exhausted"] is False


def test_benchmark_stops_at_the_budget_and_marks_sizes_not_measured(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    result = asyncio.run(
        gateway_benchmark.run_benchmark(
            BenchmarkParams(sizes=[1000, 4000, 16000], repetitions=2, warmup=0, budget_seconds=30),
            configs=[Configuration()],
            analyzer_factory=_detector(clock, 1.0),
        )
    )

    rows = _rows(result, "rules|off")
    assert [r["status"] for r in rows] == ["measured", "measured", "not_measured"]
    assert rows[2]["reason"] == "time budget reached"
    assert result["budget_exhausted"] is True
    assert result["duration_seconds"] == pytest.approx(10.0)
    assert result["configurations"][0]["fit"]["points"] == 2


def test_benchmark_cancel_keeps_what_was_measured(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    progress: list[dict[str, Any]] = []
    result = asyncio.run(
        gateway_benchmark.run_benchmark(
            BenchmarkParams(sizes=[1000, 4000], repetitions=1, warmup=0),
            configs=[Configuration()],
            analyzer_factory=_detector(clock, 0.001),
            on_progress=progress.append,
            should_cancel=lambda: any(p["done"] >= 1 for p in progress),
        )
    )

    assert result["cancelled"] is True
    assert [(r["status"], r.get("reason")) for r in _rows(result, "rules|off")] == [
        ("measured", None),
        ("not_measured", "cancelled"),
    ]
    assert progress[-1] == {"done": 2, "total": 2, "current": None}


def test_synthetic_conversation_is_deterministic_and_its_identifiers_validate() -> None:
    messages = gateway_benchmark.conversation(4000, seed=7)
    assert messages == gateway_benchmark.conversation(4000, seed=7)
    assert messages != gateway_benchmark.conversation(4000, seed=8)
    assert sum(len(m["content"]) for m in messages) == 16000
    assert {m["role"] for m in messages} == {"system", "user", "assistant"}
    found = {span.type for m in messages for span in detection.detect_regex(m["content"])}
    assert {"EMAIL", "PHONE", "IBAN", "CREDIT_CARD", "FR_SIRET"} <= found


def test_discovery_without_an_encoder_omits_those_rows_with_a_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detection, "list_guard_models", lambda: [])

    async def classify(text: str, model: str) -> None:
        raise AssertionError("no encoder to probe")

    notes: list[str] = []
    configs = asyncio.run(gateway_benchmark.discover(classify, notes))
    assert [c.id for c in configs] == ["rules|off", "rules|heuristics"]
    assert any("No encoder model is deployed" in note for note in notes)


def test_discovery_probes_each_encoder_as_pii_guard_and_classifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = [
        {"name": "gliner-multi-pii", "model": "x"},
        {"name": "prompt-guard-2-22m", "model": "y"},
    ]
    monkeypatch.setattr(detection, "list_guard_models", lambda: models)

    async def detect_async(text: str, *, guard_model: str, **_: Any) -> list[Any]:
        if guard_model != "gliner-multi-pii":
            raise detection.DetectionError("no entity head")
        return []

    async def classify(text: str, model: str) -> None:
        if model != "prompt-guard-2-22m":
            raise RuntimeError("no classifier payload")

    monkeypatch.setattr(detection, "detect_async", detect_async)
    notes: list[str] = []
    configs = asyncio.run(gateway_benchmark.discover(classify, notes))
    assert [c.id for c in configs] == [
        "rules|off",
        "rules|heuristics",
        "rules|classifier:prompt-guard-2-22m",
        "model:gliner-multi-pii|off",
        "model:gliner-multi-pii|heuristics",
        "model:gliner-multi-pii|classifier:prompt-guard-2-22m",
    ]
    assert configs[3].options().analyzers == ["regex", "model"]
    assert len(notes) == 2


def test_benchmark_api_runs_in_background_and_serves_the_latest_result(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _no_network(monkeypatch)
    monkeypatch.setattr(gateway, "build_analyzer", _detector(clock, 0.002))
    monkeypatch.setattr(gateway, "run_guardrails", lambda text, options: {"verdict": "allow"})
    monkeypatch.setattr(detection, "list_guard_models", lambda: [])

    assert client.post("/v1/security/gateway/benchmark", json={}).status_code == 401
    assert client.get("/v1/security/gateway/benchmark/latest", headers=ACME).json() == {
        "latest": None,
        "current": None,
        "failed": None,
    }
    for sizes in ([0], [5_000_000], []):
        bad = client.post("/v1/security/gateway/benchmark", headers=ACME, json={"sizes": sizes})
        assert bad.status_code == 422

    started = client.post(
        "/v1/security/gateway/benchmark",
        headers=ACME,
        json={"sizes": [1000, 4000], "repetitions": 2, "warmup": 0},
    )
    assert started.status_code == 202, started.text
    run_id = started.json()["run"]["id"]
    gateway_benchmark.wait(run_id)

    latest = client.get("/v1/security/gateway/benchmark/latest", headers=ACME).json()
    assert latest["current"] is None
    run = latest["latest"]
    assert (run["id"], run["status"]) == (run_id, "completed")
    assert run["progress"]["done"] == run["progress"]["total"] == 4
    assert run["finished_at"]
    assert [r["p50_ms"] for r in _rows(run, "rules|off")] == pytest.approx([2.0, 8.0])
    assert any("No encoder model is deployed" in note for note in run["notes"])
    assert (
        client.get(f"/v1/security/gateway/benchmark/{run_id}", headers=ACME).json()["run"]["id"]
        == run_id
    )
    assert (
        client.post("/v1/security/gateway/benchmark/nope/cancel", headers=ACME).status_code == 404
    )
    assert requests == []


def test_benchmark_is_one_at_a_time_and_needs_a_manager(client: TestClient) -> None:
    first = store.create_run({"budget_seconds": 120}, requested_by="acme")
    assert first is not None
    assert store.create_run({"budget_seconds": 120}, requested_by="acme") is None
    busy = client.post("/v1/security/gateway/benchmark", headers=ACME, json={})
    assert busy.status_code == 409
    cancelling = client.post(f"/v1/security/gateway/benchmark/{first['id']}/cancel", headers=ACME)
    assert cancelling.json()["run"]["cancel_requested"] is True
    assert store.cancel_requested(first["id"]) is True

    client_key = TenantContext(tenant_id="acme", authenticated=True, api_key_id="key-1")
    with pytest.raises(HTTPException) as denied:
        gateway_api.start_benchmark(client_key, None)
    assert denied.value.status_code == 403


def test_one_measurement_runs_the_real_rules_and_heuristics_path(clock: Clock) -> None:
    """The clock is frozen: this checks the wiring, it measures nothing."""
    messages = gateway_benchmark.conversation(1000)
    config = Configuration(guardrails="heuristics")

    async def classify(text: str, model: str) -> None:
        raise AssertionError("no classifier in this configuration")

    sample = asyncio.run(
        gateway_benchmark.measure_once(
            config,
            messages,
            analyze=gateway.build_analyzer(config.options()),
            classify=classify,
        )
    )
    assert sample.spans > 0
    assert sample.overhead == 0.0


def test_discovery_stops_probing_at_the_deadline(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        detection, "list_guard_models", lambda: [{"name": "gliner-multi-pii", "model": "x"}]
    )

    async def classify(text: str, model: str) -> None:
        raise AssertionError("probed past the deadline")

    notes: list[str] = []
    configs = asyncio.run(gateway_benchmark.discover(classify, notes, deadline=clock.t))
    assert [c.id for c in configs] == ["rules|off", "rules|heuristics"]
    assert notes == ["gliner-multi-pii was not probed: the run stopped first."]


def test_a_failed_run_is_reported_until_a_newer_result_exists(client: TestClient) -> None:
    run = store.create_run({"budget_seconds": 120}, requested_by="acme")
    assert run is not None
    store.update_run(run["id"], status="failed", error="RuntimeError")
    overview = client.get("/v1/security/gateway/benchmark/latest", headers=ACME).json()
    assert overview["latest"] is None
    assert (overview["failed"]["id"], overview["failed"]["error"]) == (run["id"], "RuntimeError")


def _other_process_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each API process has its own in-process lock: one does not exclude the other."""
    monkeypatch.setattr(store, "_memory_lock", threading.RLock())


def test_a_start_racing_another_process_loses_at_the_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _other_process_lock(monkeypatch)
    rows = store._rows
    raced: list[dict[str, Any] | None] = []

    def rows_then_the_other_process_inserts(session: Any) -> list[Any]:
        found = rows(session)
        if not raced:
            raced.append(None)
            raced[0] = store.create_run({"budget_seconds": 120}, requested_by="globex")
        return found

    monkeypatch.setattr(store, "_rows", rows_then_the_other_process_inserts)
    loser = store.create_run({"budget_seconds": 120}, requested_by="acme")
    monkeypatch.setattr(store, "_rows", rows)

    assert raced[0] is not None
    assert loser is None
    overview = store.overview()
    assert overview["current"]["id"] == raced[0]["id"]
    busy = client.post("/v1/security/gateway/benchmark", headers=ACME, json={})
    assert busy.status_code == 409


def test_two_concurrent_starts_on_one_database_leave_one_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoLock:
        def __enter__(self) -> None: ...

        def __exit__(self, *_: object) -> None: ...

    monkeypatch.setattr(store, "_memory_lock", NoLock())
    store.overview()  # table exists before the race
    barrier = threading.Barrier(2)
    results: list[dict[str, Any] | None] = []

    def start() -> None:
        barrier.wait()
        results.append(store.create_run({"budget_seconds": 120}, requested_by="acme"))

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert len(results) == 2
    assert len([r for r in results if r is not None]) == 1
