"""Workflow executor, step runners and the /v1/workflows runs API."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from docie_bench.api import app
from docie_bench.platform.workflows import step_runners
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.executor import (
    DefaultDefinitionSource,
    StepError,
    execute,
    render,
)
from docie_bench.storage.db import dispose_engine, init_engine

SPEC = {
    "name": "invoice-intake",
    "steps": [
        {
            "id": "extract",
            "kind": "extract",
            "params": {"schema": "invoice", "model": "nuextract3", "input": "{{input.text}}"},
        },
        {
            "id": "summary",
            "kind": "chat",
            "params": {
                "model": "lfm2.5-350m",
                "prompt": "Total is {{steps.extract.output.data.total}} for {{input.text}}",
            },
        },
    ],
}


def _fakes(calls: list[tuple[str, Any]], fail: str | None = None) -> dict[str, Any]:
    async def extract(params: dict[str, Any]) -> Any:
        calls.append(("extract", params))
        if fail == "extract":
            raise RuntimeError("model nuextract3 is not loaded")
        return {"data": {"total": 42.5, "lines": [{"sku": "A1"}]}}

    async def chat(params: dict[str, Any]) -> Any:
        calls.append(("chat", params))
        return {"text": "ok"}

    return {"extract": extract, "chat": chat}


def test_render_keeps_whole_value_types_and_interpolates_strings() -> None:
    context = {"input": {"doc": {"pages": 2}}, "steps": {"p": {"output": {"items": ["a", "b"]}}}}
    assert render({"d": "{{ input.doc }}"}, context) == {"d": {"pages": 2}}
    assert render(["first={{steps.p.output.items.0}} n={{input.doc.pages}}"], context) == [
        "first=a n=2"
    ]


def test_execute_threads_outputs_and_stops_on_first_failure() -> None:
    calls: list[tuple[str, Any]] = []
    spec = WorkflowSpec.model_validate(SPEC)
    run = asyncio.run(execute(spec, {"text": "INV-7"}, _fakes(calls)))
    assert run.status == "succeeded"
    assert calls[1][1]["prompt"] == "Total is 42.5 for INV-7"

    calls.clear()
    failed = asyncio.run(execute(spec, {"text": "INV-7"}, _fakes(calls, fail="extract")))
    assert failed.status == "failed"
    assert [c[0] for c in calls] == ["extract"]
    assert [s.status for s in failed.steps] == ["failed"]
    assert "nuextract3 is not loaded" in (failed.steps[0].error or "")


def test_missing_template_path_fails_the_step_cleanly() -> None:
    spec = WorkflowSpec.model_validate(
        {"name": "x", "steps": [{"id": "a", "kind": "chat", "params": {"p": "{{input.nope}}"}}]}
    )
    run = asyncio.run(execute(spec, {}, _fakes([])))
    assert run.status == "failed"
    assert "input.nope" in (run.steps[0].error or "")


def test_missing_platform_endpoint_is_a_clean_step_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Not Found"})

    runners = step_runners.build_runners(
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://platform.test"
        )
    )
    spec = WorkflowSpec.model_validate(
        {"name": "x", "steps": [{"id": "p", "kind": "pii_detect", "params": {"input": "hi"}}]}
    )
    run = asyncio.run(execute(spec, {}, runners))
    assert run.status == "failed"
    assert "not available on this platform (HTTP 404)" in (run.steps[0].error or "")


def test_default_definition_source_reads_the_definition_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = WorkflowSpec.model_validate(SPEC)
    store = types.ModuleType("docie_bench.platform.workflows.definition_store")
    store.get_workflow_spec = lambda name: saved if name == "invoice-intake" else None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, store.__name__, store)
    source = DefaultDefinitionSource()
    assert asyncio.run(source.get("invoice-intake")) == saved
    assert asyncio.run(source.get("never-saved")) is None


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    init_engine(f"sqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setenv("DOCIE_WORKFLOW_EXECUTION", "inline")
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(step_runners, "build_runners", lambda **_: _fakes(calls))
    try:
        yield TestClient(app), calls
    finally:
        dispose_engine()


def test_runs_api_runs_inline_spec_and_lists_it(client) -> None:
    http, calls = client
    started = http.post(
        "/v1/workflows/invoice-intake/runs", json={"input": {"text": "INV-7"}, "spec": SPEC}
    )
    assert started.status_code == 202, started.text
    body = started.json()
    assert body["mode"] == "inline"

    run = http.get(f"/v1/workflows/runs/{body['run_id']}").json()
    assert run["status"] == "succeeded"
    assert [s["id"] for s in run["steps"]] == ["extract", "summary"]
    assert run["steps"][0]["output"]["data"]["total"] == 42.5
    assert [c[0] for c in calls] == ["extract", "chat"]

    listed = http.get("/v1/workflows/runs", params={"workflow": "invoice-intake"}).json()
    assert [r["id"] for r in listed] == [body["run_id"]]
    assert http.get("/v1/workflows/runs", params={"status": "failed"}).json() == []

    # Cancelling a finished run leaves it as it was.
    assert http.post(f"/v1/workflows/runs/{body['run_id']}/cancel").json()["status"] == "succeeded"


def test_runs_api_404s_an_unknown_workflow_without_spec(client) -> None:
    http, _ = client
    response = http.post("/v1/workflows/never-saved/runs", json={"input": {}})
    assert response.status_code == 404
    assert http.get("/v1/workflows/runs/wfr_missing").status_code == 404


def test_progress_write_never_resurrects_a_cancelled_run(tmp_path: Path) -> None:
    from docie_bench.platform.workflows import run_store

    init_engine(f"sqlite:///{tmp_path / 'race.db'}")
    try:
        run = run_store.create_run(
            workflow="invoice-intake", inputs={}, trigger="manual", tenant_id="acme"
        )
        running = run.model_copy(update={"status": "running"})
        assert run_store.save_progress(running).status == "running"
        assert run_store.cancel_run(run.id, tenant_id="other") is None
        assert run_store.cancel_run(run.id, tenant_id="acme").status == "cancelled"
        late = running.model_copy(update={"status": "succeeded"})
        assert run_store.save_progress(late).status == "cancelled"
        assert run_store.get_owner(run.id) == "acme"
    finally:
        dispose_engine()


def test_operator_key_delegates_to_the_run_tenant_and_nothing_else_can() -> None:
    from docie_bench.security import ON_BEHALF_OF_HEADER, TenantContext, _delegated

    operator = TenantContext(tenant_id="ops", authenticated=True, operator=True)
    acted = _delegated(operator, "acme")
    assert (acted.tenant_id, acted.authenticated, acted.operator) == ("acme", True, False)
    issued = TenantContext(tenant_id="beta", authenticated=True, api_key_id="key_1")
    assert _delegated(issued, "acme") is issued
    assert _delegated(operator, None) is operator

    client = step_runners.platform_client("acme")
    try:
        assert client.headers[ON_BEHALF_OF_HEADER] == "acme"
    finally:
        asyncio.run(client.aclose())


def test_a_globex_run_never_resolves_acme_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docie_bench.platform.workflows import run_store, runs_service
    from docie_bench.security import ON_BEHALF_OF_HEADER

    connectors = {"acme": {"crm"}, "globex": {"erp"}}
    store = types.ModuleType("docie_bench.platform.workflows.connector_store")

    def deliver_step_runner(tenant_id: str, error_type: type[Exception]) -> Any:
        async def run(params: dict[str, Any]) -> Any:
            if params["connector"] not in connectors[tenant_id]:
                raise error_type(f"connector {params['connector']!r} not found")
            return {"tenant": tenant_id}

        return run

    store.deliver_step_runner = deliver_step_runner  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, store.__name__, store)

    deliver = step_runners.build_runners(tenant_id="globex")["deliver"]
    assert asyncio.run(deliver({"connector": "erp"})) == {"tenant": "globex"}
    with pytest.raises(StepError, match="'crm' not found"):
        asyncio.run(deliver({"connector": "crm"}))
    assert "deliver" not in step_runners.build_runners()

    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get(ON_BEHALF_OF_HEADER))
        return httpx.Response(200, json={"results": [{"spans": []}], "counts": {}})

    def client(tenant_id: str | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://platform.test",
            headers={ON_BEHALF_OF_HEADER: tenant_id or ""},
        )

    monkeypatch.setattr(step_runners, "platform_client", client)
    init_engine(f"sqlite:///{tmp_path / 'tenants.db'}")
    try:
        run = run_store.create_run(
            workflow="x", inputs={"text": "hi"}, trigger="manual", tenant_id="globex"
        )
        spec = WorkflowSpec.model_validate(
            {"name": "x", "steps": [{"id": "p", "kind": "pii_detect",
                                     "params": {"input": "{{input.text}}"}}]}
        )
        final = asyncio.run(runs_service.drive_run(run.id, spec))
    finally:
        dispose_engine()
    assert final is not None
    assert final.status == "succeeded", final.steps[0].error
    assert seen == ["globex"]


def test_tenant_guard_honours_on_behalf_of_only_for_operator_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Depends, FastAPI

    from docie_bench import security

    manager = security.TenantQuotaManager(
        api_keys={"ops-key": "ops"},
        auth_required=True,
        requests_per_window=100,
        window_seconds=60,
        max_concurrent=10,
        issued_key_lookup=lambda key: ("beta", "key_1") if key == "beta-key" else None,
    )
    monkeypatch.setattr(security, "get_quota_manager", lambda: manager)
    probe = FastAPI()

    @probe.get("/whoami", dependencies=[])
    def whoami(tenant: Any = Depends(security.tenant_guard)) -> dict[str, Any]:  # noqa: B008
        return {"tenant": tenant.tenant_id, "operator": tenant.operator}

    http = TestClient(probe)
    header = {security.ON_BEHALF_OF_HEADER: "acme"}
    as_ops = http.get("/whoami", headers={"x-api-key": "ops-key", **header}).json()
    as_beta = http.get("/whoami", headers={"x-api-key": "beta-key", **header}).json()
    assert as_ops == {"tenant": "acme", "operator": False}
    assert as_beta == {"tenant": "beta", "operator": False}
