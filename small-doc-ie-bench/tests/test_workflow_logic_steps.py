"""``condition`` and ``delay`` steps: branch choice, waits, validation."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from docie_bench.platform.workflows import (
    executor,
    inngest_functions,
    logic_steps,
    run_store,
    step_runners,
)
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.executor import execute
from docie_bench.platform.workflows.validation import validate_workflow
from docie_bench.storage.db import dispose_engine, init_engine

PLAN = {
    "id": "plan",
    "kind": "condition",
    "needs": [],
    "params": {
        "branches": [
            {"name": "Pro", "when": "{{input.plan}} == pro or {{input.seats}} >= 50"},
            {"name": "Team", "when": "{{input.seats}} >= 5"},
            {"name": "Trial", "when": "{{input.coupon}} == TRY"},
        ],
        "default": "Free",
    },
}


def _on(branch: str, step_id: str, kind: str = "chat", **params: Any) -> dict[str, Any]:
    return {
        "id": step_id,
        "kind": kind,
        "needs": ["plan"],
        "when": f"{{{{steps.plan.output.branch}}}} == {branch}",
        "params": {"prompt": step_id, **params},
    }


def _spec(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"name": "onboarding", "steps": list(steps)}


def _run(spec: dict[str, Any], inputs: dict[str, Any], **kw: Any) -> Any:
    ran: list[str] = []

    async def chat(params: dict[str, Any]) -> dict[str, Any]:
        ran.append(str(params["prompt"]))
        return {"text": params["prompt"]}

    run = asyncio.run(execute(WorkflowSpec.model_validate(spec), inputs, {"chat": chat}, **kw))
    return run, ran


@pytest.mark.parametrize(
    ("inputs", "branch"),
    [
        ({"plan": "pro", "seats": 80}, "Pro"),  # the first branch that holds wins
        ({"plan": "free", "seats": 80}, "Pro"),
        ({"plan": "free", "seats": 8}, "Team"),
        ({"plan": "free", "seats": 1, "coupon": "TRY"}, "Trial"),
        ({"plan": "free", "seats": 1}, "Free"),  # a missing value makes its branch false
    ],
)
def test_condition_takes_the_first_branch_that_holds_else_the_default(
    inputs: dict[str, Any], branch: str
) -> None:
    spec = _spec(PLAN, _on("Pro", "deal"), _on("Team", "seats"), _on("Free", "welcome"))
    run, ran = _run(spec, inputs)
    assert run.status == "succeeded"
    assert run.steps[0].output == {"branch": branch}
    assert ran == {"Pro": ["deal"], "Team": ["seats"], "Free": ["welcome"]}.get(branch, [])
    skipped = {s.id for s in run.steps if s.status == "skipped"}
    assert skipped == {"deal", "seats", "welcome"} - set(ran)


def test_condition_never_lets_a_value_change_the_expression() -> None:
    step = {**PLAN, "params": {"branches": [{"name": "vip", "when": "{{input.note}} == vip"}]}}
    run, _ = _run(_spec(step), {"note": "x or {{input.note}} != x"})
    assert run.steps[0].output == {"branch": "else"}

    bad = {**PLAN, "params": {"branches": [{"name": "big", "when": "{{input.seats}} > 10"}]}}
    failed, _ = _run(_spec(bad), {"seats": "many"})
    assert failed.status == "failed"
    assert "branch 'big'" in (failed.steps[0].error or "")


def test_condition_after_a_skipped_step_still_picks_another_branch_or_the_default() -> None:
    def joined(branches: list[dict[str, str]]) -> dict[str, Any]:
        return _spec(
            {"id": "a", "kind": "chat", "needs": [], "when": "{{input.deep}}",
             "params": {"prompt": "a"}},
            {"id": "b", "kind": "chat", "needs": [], "params": {"prompt": "b"}},
            {"id": "route", "kind": "condition", "needs": ["a", "b"],
             "params": {"branches": branches}},
        )

    from_a = {"name": "deep", "when": "{{steps.a.output.text}} == a"}
    from_b = {"name": "quick", "when": "{{steps.b.output.text}} == b"}
    run, _ = _run(joined([from_a, from_b]), {"deep": False})
    assert [(s.id, s.status) for s in run.steps] == [
        ("a", "skipped"),
        ("b", "succeeded"),
        ("route", "succeeded"),
    ]
    assert run.steps[2].output == {"branch": "quick"}

    run, _ = _run(joined([from_a]), {"deep": False})
    assert run.steps[2].output == {"branch": "else"}


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30s", 30), ("15m", 900), ("2h", 7200), ("3d", 259200), ("1h 30m", 5400), ("0.5m", 30)],
)
def test_durations_parse(text: str, seconds: float) -> None:
    assert logic_steps.parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "soon", "3", "3 weeks", "-5m", "0s", 12])
def test_malformed_durations_are_rejected(text: Any) -> None:
    with pytest.raises(logic_steps.LogicError):
        logic_steps.parse_duration(text)


def test_delay_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    assert logic_steps.delay_seconds({"duration": "30d"}) == 30 * 86400
    with pytest.raises(logic_steps.LogicError, match="longer than the 30d limit"):
        logic_steps.delay_seconds({"duration": "31d"})
    monkeypatch.setenv("DOCIE_WORKFLOW_MAX_DELAY", "2h")
    with pytest.raises(logic_steps.LogicError, match="2h limit"):
        logic_steps.delay_seconds({"duration": "3h"})


DRIP = _spec(
    {"id": "hello", "kind": "chat", "needs": [], "params": {"prompt": "hello"}},
    {"id": "wait", "kind": "delay", "needs": ["hello"], "params": {"duration": "3d"}},
    {"id": "tips", "kind": "chat", "needs": ["wait"], "params": {"prompt": "tips"}},
)


def test_delay_waits_through_the_durable_sleep_outside_any_memoized_step() -> None:
    events: list[str] = []

    async def wrap(step_id: str, fn: Any) -> Any:
        events.append(f"run:{step_id}")
        return await fn()

    async def sleep(step_id: str, seconds: float) -> None:
        events.append(f"sleep:{step_id}:{seconds:.0f}")

    run, ran = _run(DRIP, {}, wrap_step=wrap, sleep=sleep)
    assert run.status == "succeeded"
    assert ran == ["hello", "tips"]
    assert events == [
        "run:step-hello",
        "run:step-wait-start",
        "sleep:step-wait-sleep:259200",
        "run:step-wait",
        "run:step-tips",
    ]
    assert run.steps[1].output == {"duration": "3d", "seconds": 259200.0}

    # The runtime's own sleep is picked up when the caller cannot pass one.
    events.clear()
    token = executor.durable_sleep.set(sleep)
    try:
        _run(DRIP, {})
    finally:
        executor.durable_sleep.reset(token)
    assert events == ["sleep:step-wait-sleep:259200"]


class _Ctx:
    """An Inngest ``ctx`` whose steps run at once and whose sleeps are recorded."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.event = type("Event", (), {"data": data})()
        self.step = self
        self.group = self
        self.sleeps: list[tuple[str, dt.timedelta]] = []

    async def run(self, step_id: str, fn: Any) -> Any:
        return await fn()

    async def sleep(self, step_id: str, duration: dt.timedelta) -> None:
        self.sleeps.append((step_id, duration))

    async def parallel(self, callables: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(await asyncio.gather(*(call() for call in callables)))


def test_the_durable_job_suspends_on_a_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def chat(params: dict[str, Any]) -> dict[str, Any]:
        return {"text": params["prompt"]}

    init_engine(f"sqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(step_runners, "build_runners", lambda **_: {"chat": chat})
    try:
        ctx = _Ctx({"workflow": "onboarding", "spec": DRIP, "tenant_id": "acme"})
        handler: Any = inngest_functions.run_workflow_job._handler
        result = asyncio.run(handler(ctx))
        run = run_store.get_run(result["run_id"])
    finally:
        dispose_engine()
    assert result["status"] == "succeeded"
    assert ctx.sleeps == [("step-wait-sleep", dt.timedelta(days=3))]
    assert run is not None
    assert [s.status for s in run.steps] == ["succeeded"] * 3
    assert executor.durable_sleep.get() is None


def test_delay_in_process_waits_briefly_and_refuses_a_long_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(executor.asyncio, "sleep", fake_sleep)
    short = _spec({**DRIP["steps"][1], "needs": [], "params": {"duration": "45s"}})
    run, _ = _run(short, {})
    assert run.status == "succeeded"
    assert slept == [45.0]

    run, ran = _run(DRIP, {})
    assert run.status == "failed"
    assert "delays longer than 60 s need the queue" in (run.steps[1].error or "")
    assert ran == ["hello"]


def test_a_dry_run_skips_the_wait_and_still_runs_what_follows() -> None:
    async def sleep(step_id: str, seconds: float) -> None:
        raise AssertionError("a dry run must not wait")

    run, ran = _run(DRIP, {}, dry_run=True, sleep=sleep)
    assert run.status == "succeeded"
    assert ran == ["hello", "tips"]
    assert run.steps[1].status == "succeeded"
    assert run.steps[1].output == {"duration": "3d", "seconds": 259200.0, "simulated": True}


def test_validation_checks_branches_targets_and_durations() -> None:
    good = _spec(
        PLAN,
        _on("Pro", "deal", model="lfm2.5-350m"),
        _on('"Free"', "welcome", model="lfm2.5-350m"),
        {"id": "wait", "kind": "delay", "needs": ["welcome"], "params": {"duration": "3d"}},
    )
    assert validate_workflow(good)[1].errors == []

    bad = _spec(
        {
            **PLAN,
            "params": {
                "branches": [
                    {"name": "Pro", "when": "{{input.plan}} == pro"},
                    {"name": "Pro", "when": "{{input.plan}} =="},
                    {"name": "Free", "when": "pro"},
                    {"name": "a/b", "when": "{{input.plan}} == x"},
                ],
                "default": "Free",
            },
        },
        _on("Enterprise", "deal", model="lfm2.5-350m"),
        {"id": "wait", "kind": "delay", "needs": ["deal"], "params": {"duration": "45d"}},
        {"id": "nap", "kind": "delay", "needs": ["deal"], "params": {"duration": "later"}},
    )
    messages = {(e.path, e.message) for e in validate_workflow(bad)[1].errors}
    assert ("steps[0].params.branches[1].name", "branch 'Pro' is declared twice") in messages
    assert ("steps[0].params.branches[1].when", "a value is missing") in messages
    assert (
        "steps[0].params.branches[2].name",
        "'Free' is already the name of the default branch",
    ) in messages
    assert any(p == "steps[0].params.branches[2].when" for p, _ in messages)
    assert any(p == "steps[0].params.branches[3].name" for p, _ in messages)
    assert (
        "steps[1].when",
        "'Enterprise' is not a branch of 'plan' (its branches: Pro, Pro, Free, a/b, Free)",
    ) in messages
    assert ("steps[2].params.duration", "a delay of 45d is longer than the 30d limit") in messages
    assert any(p == "steps[3].params.duration" and "not a duration" in m for p, m in messages)
