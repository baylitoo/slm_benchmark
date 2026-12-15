"""Graph execution of workflows: ``needs``, ``when``, skipped steps, dry runs."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from docie_bench.api import app
from docie_bench.platform.workflows import (
    conditions,
    inngest_functions,
    run_store,
    step_runners,
)
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.dry_run import mask_secrets
from docie_bench.platform.workflows.executor import execute
from docie_bench.storage.db import dispose_engine, init_engine


def _spec(*steps: dict[str, Any]) -> WorkflowSpec:
    return WorkflowSpec.model_validate({"name": "contract-review", "steps": list(steps)})


def _step(step_id: str, kind: str = "chat", **extra: Any) -> dict[str, Any]:
    return {"id": step_id, "kind": kind, "params": {"prompt": step_id}, **extra}


class Recorder:
    """Fake runners that record each call and when it started and ended."""

    def __init__(self, delay: float = 0.0, outputs: dict[str, Any] | None = None) -> None:
        self.delay = delay
        self.outputs = outputs or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.spans: dict[str, tuple[float, float]] = {}

    def runners(self) -> dict[str, Any]:
        def runner(kind: str) -> Any:
            async def run(params: dict[str, Any]) -> Any:
                name = str(params.get("prompt") or kind)
                self.calls.append((kind, params))
                started = time.perf_counter()
                await asyncio.sleep(self.delay)
                self.spans[name] = (started, time.perf_counter())
                return self.outputs.get(name, {"text": name})

            return run

        return {kind: runner(kind) for kind in ("chat", "extract", "guardrails", "http", "agent")}

    @property
    def ran(self) -> list[str]:
        return [str(params.get("prompt")) for _, params in self.calls]


def _run(spec: WorkflowSpec, recorder: Recorder, inputs: dict[str, Any] | None = None, **kw: Any):
    return asyncio.run(execute(spec, inputs or {}, recorder.runners(), **kw))


def _statuses(run: Any) -> dict[str, str]:
    return {step.id: step.status for step in run.steps}


DIAMOND = _spec(
    _step("parse", needs=[]),
    _step("left", needs=["parse"]),
    _step("right", needs=["parse"]),
    _step("merge", needs=["left", "right"]),
)


def test_diamond_runs_in_dependency_order_with_branches_together() -> None:
    recorder = Recorder(delay=0.15)
    run = _run(DIAMOND, recorder)
    assert run.status == "succeeded"
    assert [s.id for s in run.steps] == ["parse", "left", "right", "merge"]
    spans = recorder.spans
    assert spans["parse"][1] <= min(spans["left"][0], spans["right"][0])
    # The branches overlap: each starts before the other ends.
    assert spans["left"][0] < spans["right"][1]
    assert spans["right"][0] < spans["left"][1]
    assert max(spans["left"][1], spans["right"][1]) <= spans["merge"][0]


def test_durable_runtime_gets_one_step_per_step_and_branches_as_one_batch() -> None:
    wrapped: list[str] = []
    batches: list[int] = []

    async def wrap(step_id: str, fn: Any) -> Any:
        wrapped.append(step_id)
        return await fn()

    async def batch(calls: tuple[Any, ...]) -> list[Any]:
        batches.append(len(calls))
        return [await call() for call in calls]

    run = _run(DIAMOND, Recorder(), wrap_step=wrap, run_batch=batch)
    assert run.status == "succeeded"
    assert wrapped == ["step-parse", "step-left", "step-right", "step-merge"]
    assert batches == [2]


def test_linear_spec_without_needs_runs_one_step_at_a_time_in_listed_order() -> None:
    recorder = Recorder(delay=0.02)
    run = _run(_spec(_step("a"), _step("b"), _step("c")), recorder)
    assert run.status == "succeeded"
    assert recorder.ran == ["a", "b", "c"]
    assert recorder.spans["a"][1] <= recorder.spans["b"][0] <= recorder.spans["c"][0]
    assert all(step.reason is None for step in run.steps)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (_spec(_step("a", needs=["b"]), _step("b", needs=["a"])), "dependency cycle: a needs b"),
        (_spec(_step("a", needs=[]), _step("b", needs=["nope"])), "'nope', which is not a step"),
        (_spec(_step("a", needs=["a"])), "cannot need itself"),
        (_spec(_step("a"), _step("a")), "duplicate step id 'a'"),
    ],
)
def test_a_graph_that_cannot_be_ordered_fails_before_any_step(
    spec: WorkflowSpec, message: str
) -> None:
    recorder = Recorder()
    run = _run(spec, recorder)
    assert run.status == "failed"
    assert recorder.calls == []
    assert [s.id for s in run.steps] == ["definition"]
    assert message in (run.steps[0].error or "")


@pytest.mark.parametrize(
    ("when", "values", "expected"),
    [
        ("{{v}} == allow", {"v": "allow"}, True),
        ("{{v}} == allow", {"v": "block"}, False),
        ("{{v}} != 'purchase order'", {"v": "invoice"}, True),
        ("{{v}} == purchase order", {"v": "purchase order"}, True),
        ("{{n}} >= 1000 and not {{draft}}", {"n": 1200.5, "draft": False}, True),
        ("{{n}} < 10 or {{n}} > 100", {"n": "50"}, False),
        ('{{c}} in [FR, BE, "United Kingdom"]', {"c": "United Kingdom"}, True),
        ("{{c}} not in [FR, BE]", {"c": "FR"}, False),
        ("pii in {{tags}}", {"tags": ["pii", "finance"]}, True),
        ("not ({{a}} or {{b}})", {"a": "", "b": "false"}, True),
        ("{{flag}} == true", {"flag": "yes"}, True),
        ("{{n}} == 3", {"n": "3.0"}, True),
        ("{{items}}", {"items": []}, False),
        ("{{v}} == null", {"v": None}, True),
        # A value is one operand: its text never becomes part of the condition.
        ("{{v}} == allow", {"v": "block or true"}, False),
        ("{{v}}", {"v": "false"}, False),
        # Money-like objects compare through their amount (else value).
        ("{{t}} > 10000", {"t": {"amount": 1250.0, "currency": "EUR"}}, False),
        ("{{t}} >= 1250", {"t": {"amount": 1250.0, "currency": "EUR"}}, True),
        ("{{t}} == 1250", {"t": {"amount": "1 250,00", "currency": "EUR"}}, True),
        ("{{t}} != 1250", {"t": {"value": 99, "unit": "kg"}}, True),
        ("10000 < {{t}}", {"t": {"value": 12000.5}}, True),
        ("{{t}} == 5", {"t": {"currency": "EUR"}}, False),
        ("{{t}} == 5", {"t": {"amount": {"amount": 5}}}, False),
        # Written numbers, English and French.
        ("{{n}} > 1000", {"n": "1 250,00"}, True),
        ("{{n}} > 1000", {"n": "1\u202f250,00"}, True),
        ("{{n}} == 1250", {"n": "1,250.00"}, True),
        ("{{n}} == 1250", {"n": "1,250"}, True),
        ("{{n}} == 1250.5", {"n": "1.250,50"}, True),
        ("{{n}} < 13", {"n": "12,5"}, True),
        ("{{n}} == -1250000", {"n": "-1 250 000"}, True),
        ("{{n}} == 1250", {"n": "EUR 1250"}, False),
        ("{{n}} == 125000", {"n": "12,50,00"}, False),
    ],
)
def test_condition_grammar(when: str, values: dict[str, Any], expected: bool) -> None:
    assert conditions.evaluate(conditions.parse(when), values.__getitem__) is expected


@pytest.mark.parametrize(
    "when",
    ["", "{{v}} ==", "{{v}} == allow)", "{{ v", "{{v}} === x", "[{{v}}", "{{v}} = x", "allow"],
)
def test_malformed_conditions_are_rejected(when: str) -> None:
    with pytest.raises(conditions.ConditionError):
        conditions.parse(when)


@pytest.mark.parametrize(
    "value",
    [
        {"currency": "EUR"},
        {"amount": None},
        {"amount": True},
        {"amount": [1]},
        [1250],
        "1 25 0",
        "a lot",
    ],
)
def test_a_value_that_is_not_a_number_still_fails_an_ordering(value: Any) -> None:
    node = conditions.parse("{{total}} > 10000")
    with pytest.raises(conditions.ConditionError, match="compares numbers"):
        conditions.evaluate(node, {"total": value}.__getitem__)


def _gated(when: str) -> WorkflowSpec:
    return _spec(
        _step("check", "guardrails", needs=[]),
        _step("send", "http", needs=["check"], when=when),
    )


def test_when_true_runs_the_step_and_false_skips_it_with_a_reason() -> None:
    recorder = Recorder(outputs={"check": {"verdict": "allow"}})
    run = _run(_gated("{{steps.check.output.verdict}} == allow"), recorder)
    assert _statuses(run) == {"check": "succeeded", "send": "succeeded"}

    recorder = Recorder(outputs={"check": {"verdict": "block"}})
    run = _run(_gated("{{steps.check.output.verdict}} == allow"), recorder)
    assert run.status == "succeeded"
    assert _statuses(run) == {"check": "succeeded", "send": "skipped"}
    assert recorder.ran == ["check"]
    assert run.steps[1].reason == "condition not met: {{steps.check.output.verdict}} == allow"
    assert run.steps[1].error is None


def test_when_syntax_error_fails_the_run_before_any_step() -> None:
    recorder = Recorder()
    run = _run(_gated("{{steps.check.output.verdict}} === allow"), recorder)
    assert run.status == "failed"
    assert recorder.calls == []
    assert [(s.id, s.status) for s in run.steps] == [("send", "failed")]
    assert "condition" in (run.steps[0].error or "")


def test_when_never_runs_the_step_on_a_missing_or_incomparable_value() -> None:
    recorder = Recorder(outputs={"check": {"verdict": "allow"}})
    missing = _run(_gated("not {{steps.check.output.blocked}}"), recorder)
    assert _statuses(missing) == {"check": "succeeded", "send": "skipped"}
    assert "has no value" in (missing.steps[1].reason or "")

    incomparable = _run(_gated("{{steps.check.output.verdict}} > 3"), recorder)
    assert incomparable.status == "failed"
    assert "compares numbers" in (incomparable.steps[1].error or "")
    assert "send" not in recorder.ran


def test_skips_propagate_and_a_merge_runs_on_the_branch_that_succeeded() -> None:
    spec = _spec(
        _step("parse", needs=[]),
        _step("flagged", needs=["parse"], when="{{input.flag}}"),
        _step("after_flagged", needs=["flagged"]),
        _step("plain", needs=["parse"]),
        _step("merge", needs=["after_flagged", "plain"]),
        {
            "id": "report",
            "kind": "chat",
            "needs": ["merge", "flagged"],
            "params": {"prompt": "report {{steps.flagged.output.text}}"},
        },
    )
    recorder = Recorder()
    run = _run(spec, recorder, {"flag": False})
    assert run.status == "succeeded"
    assert _statuses(run) == {
        "parse": "succeeded",
        "flagged": "skipped",
        "plain": "succeeded",
        "after_flagged": "skipped",
        "merge": "succeeded",
        "report": "skipped",
    }
    reasons = {s.id: s.reason for s in run.steps}
    assert reasons["after_flagged"] == "every step it needs was skipped ('flagged')"
    assert reasons["report"] == "it reads the output of skipped step 'flagged'"
    assert recorder.ran == ["parse", "plain", "merge"]

    everything = _run(spec, Recorder(), {"flag": True})
    assert set(_statuses(everything).values()) == {"succeeded"}


def test_linear_spec_keeps_running_after_a_skipped_step_unless_it_reads_its_output() -> None:
    spec = _spec(
        _step("parse"),
        _step("redact", when="{{input.redact}}"),
        _step("summary"),
        {
            "id": "publish",
            "kind": "chat",
            "params": {"prompt": "publish {{steps.redact.output.text}}"},
        },
        _step("archive"),
    )
    recorder = Recorder()
    run = _run(spec, recorder, {"redact": False})
    assert run.status == "succeeded"
    assert _statuses(run) == {
        "parse": "succeeded",
        "redact": "skipped",
        "summary": "succeeded",
        "publish": "skipped",
        "archive": "succeeded",
    }
    assert run.steps[3].reason == "it reads the output of skipped step 'redact'"
    assert recorder.ran == ["parse", "summary", "archive"]


def test_a_failed_branch_lets_its_sibling_finish_and_starts_nothing_after() -> None:
    recorder = Recorder(delay=0.02)
    runners = recorder.runners()

    async def boom(params: dict[str, Any]) -> Any:
        raise RuntimeError("deployment nuextract3 is not ready")

    runners["extract"] = boom
    spec = _spec(
        _step("parse", needs=[]),
        _step("left", "extract", needs=["parse"]),
        _step("right", needs=["parse"]),
        _step("merge", needs=["left", "right"]),
    )
    run = asyncio.run(execute(spec, {}, runners))
    assert run.status == "failed"
    assert _statuses(run) == {"parse": "succeeded", "left": "failed", "right": "succeeded"}
    assert "merge" not in recorder.ran


def test_mask_secrets_hides_credentials_wherever_they_sit() -> None:
    masked = mask_secrets(
        {
            "url": "https://user:hunter2@hooks.example.com/in?api_key=abc123&id=7",
            "headers": {"Authorization": "Bearer sk-live-1", "X-Trace": "t1"},
            "body": '{"password": "hunter2", "total": 42.5, "max_tokens": 64}',
            "note": "Bearer sk-live-2 was used",
        }
    )
    for secret in ("hunter2", "sk-live", "abc123"):
        assert secret not in str(masked)
    assert masked["url"] == "https://***@hooks.example.com/in?api_key=***&id=7"
    assert masked["headers"]["X-Trace"] == "t1"
    assert masked["body"] == '{"password": "***", "total": 42.5, "max_tokens": 64}'


DRY_SPEC = {
    "name": "contract-review",
    "steps": [
        {"id": "extract", "kind": "extract", "needs": [], "params": {"prompt": "extract"}},
        {
            "id": "notify",
            "kind": "http",
            "needs": ["extract"],
            "params": {
                "url": "https://hooks.example.com/in?token=s3cr3t",
                "body": {"total": "{{steps.extract.output.total}}", "api_key": "k-123"},
            },
        },
        {"id": "triage", "kind": "agent", "needs": ["extract"], "params": {"prompt": "triage"}},
        {
            "id": "lookup",
            "kind": "agent",
            "needs": ["extract"],
            "params": {"prompt": "lookup", "read_only": True},
        },
        {"id": "audit", "kind": "chat", "needs": ["notify"], "params": {"prompt": "audit"}},
        {"id": "summary", "kind": "chat", "needs": ["notify", "lookup"]},
    ],
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    init_engine(f"sqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setenv("DOCIE_WORKFLOW_EXECUTION", "inline")
    recorder = Recorder(outputs={"extract": {"total": 42.5}})
    monkeypatch.setattr(step_runners, "build_runners", lambda **_: recorder.runners())
    try:
        yield TestClient(app), recorder
    finally:
        dispose_engine()


def test_dry_run_never_calls_a_write_runner_and_stays_out_of_the_default_list(client) -> None:
    http, recorder = client
    started = http.post(
        "/v1/workflows/contract-review/runs",
        json={"input": {}, "spec": DRY_SPEC, "dry_run": True, "trigger": "manual"},
    )
    assert started.status_code == 202, started.text
    run = http.get(f"/v1/workflows/runs/{started.json()['run_id']}").json()
    assert run["status"] == "succeeded"
    assert run["dry_run"] is True
    steps = {s["id"]: s for s in run["steps"]}
    assert {sid: s["status"] for sid, s in steps.items()} == {
        "extract": "succeeded",
        "notify": "skipped",
        "triage": "skipped",
        "lookup": "succeeded",
        "audit": "skipped",
        "summary": "succeeded",
    }
    assert [kind for kind, _ in recorder.calls] == ["extract", "agent", "chat"]
    assert steps["notify"]["output"] == {
        "simulated": True,
        "would_send": {
            "url": "https://hooks.example.com/in?token=***",
            "body": {"total": 42.5, "api_key": "***"},
        },
    }
    assert steps["notify"]["reason"].startswith("dry run")
    assert steps["audit"]["reason"] == "every step it needs was skipped ('notify')"

    real = http.post("/v1/workflows/contract-review/runs", json={"spec": DRY_SPEC}).json()
    assert "http" in {kind for kind, _ in recorder.calls}
    listed = http.get("/v1/workflows/runs").json()
    assert [r["id"] for r in listed] == [real["run_id"]]
    assert listed[0]["dry_run"] is False
    everything = http.get("/v1/workflows/runs", params={"include_dry_runs": "true"}).json()
    assert {r["id"] for r in everything} == {real["run_id"], started.json()["run_id"]}


class _FakeCtx:
    """An Inngest ``ctx``: steps run at once, a group runs its steps together
    and hands the results back in reverse."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.event = type("Event", (), {"data": data})()
        self.step = self
        self.group = self
        self.step_ids: list[str] = []
        self.groups: list[int] = []

    async def run(self, step_id: str, fn: Any) -> Any:
        self.step_ids.append(step_id)
        return await fn()

    async def parallel(self, callables: tuple[Any, ...]) -> tuple[Any, ...]:
        self.groups.append(len(callables))
        return tuple(reversed(await asyncio.gather(*(call() for call in callables))))


def test_durable_job_groups_a_wave_and_keeps_the_dry_run_of_its_event(client) -> None:
    _, recorder = client
    spec = {
        "name": "contract-review",
        "steps": [
            {"id": "extract", "kind": "extract", "needs": [], "params": {"prompt": "extract"}},
            {"id": "left", "kind": "chat", "needs": ["extract"], "params": {"prompt": "left"}},
            {"id": "right", "kind": "chat", "needs": ["extract"], "params": {"prompt": "right"}},
            {
                "id": "notify",
                "kind": "http",
                "needs": ["left", "right"],
                "params": {"url": "https://hooks.example.com/in", "prompt": "notify"},
            },
        ],
    }
    ctx = _FakeCtx(
        {"workflow": "contract-review", "spec": spec, "tenant_id": "acme", "dry_run": True}
    )
    handler: Any = inngest_functions.run_workflow_job._handler
    result = asyncio.run(handler(ctx))
    assert result["status"] == "succeeded"
    assert ctx.step_ids == ["prepare", "step-extract", "step-left", "step-right"]
    assert ctx.groups == [2]
    run = run_store.get_run(result["run_id"])
    assert run is not None
    assert run.dry_run is True
    assert _statuses(run) == {
        "extract": "succeeded",
        "left": "succeeded",
        "right": "succeeded",
        "notify": "skipped",
    }
    assert "notify" not in recorder.ran


def test_a_run_table_created_before_dry_runs_gains_the_column(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE workflow_runs (id VARCHAR(64) PRIMARY KEY, workflow VARCHAR(128),"
                " tenant_id VARCHAR(128), status VARCHAR(32), trigger VARCHAR(32),"
                " schedule_id VARCHAR(128), input_json JSON, steps_json JSON,"
                " created_at DATETIME, finished_at DATETIME)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO workflow_runs (id, workflow, tenant_id, status, trigger, input_json,"
                " steps_json, created_at) VALUES ('wfr_old', 'invoice-intake', 'acme',"
                " 'succeeded', 'manual', '{}', '[]', '2026-12-01 10:00:00')"
            )
        )
    engine.dispose()
    init_engine(url)
    try:
        run_store.create_run(
            workflow="invoice-intake", inputs={}, trigger="manual", tenant_id="acme", dry_run=True
        )
        assert [r.id for r in run_store.list_runs(include_dry_runs=False)] == ["wfr_old"]
        assert len(run_store.list_runs()) == 2
    finally:
        dispose_engine()
