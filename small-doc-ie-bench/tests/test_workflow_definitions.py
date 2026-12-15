"""Workflow definitions: store, validation and the /v1/workflows CRUD routes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from docie_bench.platform.workflows import definition_store as store
from docie_bench.platform.workflows import definitions_api
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.validation import validate_workflow
from docie_bench.storage.db import dispose_engine, init_engine


def _invoice(**overrides) -> dict:
    spec = {
        "name": "invoice-intake",
        "description": "Parse, extract, anonymize",
        "steps": [
            {"id": "parse", "kind": "parse", "params": {"strategy": "auto"}},
            {
                "id": "extract",
                "kind": "extract",
                "params": {
                    "schema": "invoice",
                    "model": "nuextract3",
                    "input": "{{steps.parse.output}}",
                },
            },
            {
                "id": "anonymize",
                "kind": "anonymize",
                "params": {"operators": "replace", "input": "{{ steps.extract.output }}"},
            },
        ],
    }
    spec.update(overrides)
    return spec


@pytest.fixture
def db(tmp_path: Path):
    init_engine(f"sqlite:///{tmp_path / 'workflows.db'}")
    yield
    dispose_engine()


@pytest.fixture
def client(db) -> TestClient:
    app = FastAPI()
    app.include_router(definitions_api.router)
    sibling = APIRouter(prefix="/v1/workflows")
    sibling.add_api_route("/runs", lambda: {"sibling": "runs"}, methods=["GET"])
    app.include_router(sibling)
    return TestClient(app)


def test_store_round_trip_bumps_version(db) -> None:
    spec = WorkflowSpec.model_validate(_invoice())
    assert store.create_workflow(spec)["version"] == 1
    with pytest.raises(store.WorkflowConflictError):
        store.create_workflow(spec)
    updated = store.update_workflow(
        spec.name, spec.model_copy(update={"description": "v2"}), enabled=False
    )
    assert (updated["version"], updated["enabled"], updated["description"]) == (2, False, "v2")
    assert store.get_workflow_spec("invoice-intake") == spec.model_copy(
        update={"description": "v2"}
    )
    store.delete_workflow(spec.name)
    assert store.list_workflows() == []


def test_store_creates_its_table_lazily(db) -> None:
    from sqlalchemy import text

    from docie_bench.storage import db as storage

    assert storage._engine is not None
    with storage._engine.begin() as connection:
        connection.execute(text("DROP TABLE workflow_definitions"))
    store._ensured.clear()
    assert store.list_workflows() == []


def test_validation_flags_forward_refs_duplicates_and_params() -> None:
    _, ok = validate_workflow(_invoice())
    assert ok.valid, ok.errors
    bad = _invoice(
        steps=[
            {"id": "parse", "kind": "parse", "params": {"document": "{{steps.chunk.output}}"}},
            {"id": "parse", "kind": "chunk", "params": {"size": "big", "colour": "red"}},
            {"id": "embed", "kind": "embed", "params": {"input": "{{steps.embed.output}}"}},
        ]
    )
    _, report = validate_workflow(bad)
    messages = {(e.path, e.message) for e in report.errors}
    assert ("steps[0].params", "{{steps.chunk}} does not name an earlier step") in messages
    assert ("steps[1].id", "duplicate step id 'parse'") in messages
    assert ("steps[1].params.size", "must be an integer") in messages
    assert ("steps[1].params.colour", "unknown param for a chunk step") in messages
    assert ("steps[2].params.model", "is required") in messages
    assert ("steps[2].params", "step 'embed' cannot reference its own output") in messages


def test_crud_routes_and_siblings_are_not_shadowed(client: TestClient) -> None:
    assert client.get("/v1/workflows/runs").json() == {"sibling": "runs"}
    assert [s["kind"] for s in client.get("/v1/workflows/steps").json()][:3] == [
        "parse",
        "chunk",
        "embed",
    ]
    assert client.post("/v1/workflows", json=_invoice()).status_code == 201
    assert client.post("/v1/workflows", json=_invoice()).status_code == 409
    assert client.post("/v1/workflows", json=_invoice(name="runs")).status_code == 422
    put = client.put("/v1/workflows/invoice-intake", json=_invoice(enabled=False))
    assert (put.json()["version"], put.json()["enabled"]) == (2, False)
    assert client.get("/v1/workflows/invoice-intake").json()["steps"][1]["kind"] == "extract"
    assert client.post("/v1/workflows/validate", json={"name": "x", "steps": []}).json()[
        "valid"
    ] is False
    assert client.delete("/v1/workflows/invoice-intake").status_code == 200
    missing = client.get("/v1/workflows/invoice-intake")
    assert missing.status_code == 404
    assert missing.headers["x-docie-error"] == "not_found"


def _graph(steps: list[dict]) -> dict:
    return {"name": "contract-review", "steps": steps}


def test_validation_accepts_a_branching_graph_with_a_condition() -> None:
    spec, report = validate_workflow(
        _graph(
            [
                {"id": "parse", "kind": "parse", "needs": []},
                {
                    "id": "detect",
                    "kind": "pii_detect",
                    "needs": ["parse"],
                    "params": {"input": "{{steps.parse.output.text}}"},
                },
                {
                    "id": "summary",
                    "kind": "chat",
                    "needs": ["parse"],
                    "when": "{{input.summarize}}",
                    "params": {"model": "lfm2.5-350m", "prompt": "{{steps.parse.output.text}}"},
                },
                {
                    "id": "send",
                    "kind": "http",
                    "needs": ["detect", "summary"],
                    "when": "{{steps.detect.output.counts}} != 0",
                    "params": {
                        "url": "https://example.test/hook",
                        "body": "{{steps.summary.output.text}}",
                    },
                },
            ]
        )
    )
    assert report.valid, report.errors
    assert spec is not None
    assert spec.steps[3].needs == ["detect", "summary"]


def test_validation_flags_unknown_needs_cycles_sibling_refs_and_bad_conditions() -> None:
    _, report = validate_workflow(
        _graph(
            [
                {"id": "parse", "kind": "parse", "needs": ["ghost"]},
                {"id": "a", "kind": "chunk", "needs": ["b"]},
                {"id": "b", "kind": "chunk", "needs": ["a"]},
                {"id": "left", "kind": "pii_detect", "needs": ["parse"]},
                {
                    "id": "right",
                    "kind": "pii_detect",
                    "needs": ["parse"],
                    "when": "{{steps.left.output}",
                    "params": {"input": "{{steps.left.output}}"},
                },
                {"id": "last", "kind": "pii_detect", "needs": ["right"], "when": "always"},
            ]
        )
    )
    messages = {(e.path, e.message) for e in report.errors}
    assert ("steps[0].needs", "'ghost' is not a step of this workflow") in messages
    assert ("steps[1].needs", "step 'a' is part of a dependency cycle") in messages
    assert ("steps[2].needs", "step 'b' is part of a dependency cycle") in messages
    # A parallel branch is not upstream, even though it is listed earlier.
    assert ("steps[4].params", "{{steps.left}} does not name an earlier step") in messages
    assert ("steps[4].when", "has a malformed {{...}} reference") in messages
    assert (
        "steps[5].when",
        "must reference a value, e.g. {{steps.check.output.verdict}} == allow",
    ) in messages


def test_catalog_declares_outputs_pickers_and_external_writes(client: TestClient) -> None:
    kinds = {k["kind"]: k for k in client.get("/v1/workflows/steps").json()}
    assert {o["path"] for o in kinds["parse"]["outputs"]} >= {"text", "markdown", "pages"}
    assert all(k["outputs"] for k in kinds.values())
    assert {p["name"]: p["picker"] for p in kinds["extract"]["params"]} == {
        "schema": "schema",
        "model": "model",
        "input": None,
    }
    assert [k for k, v in kinds.items() if v["writes_external"]] == ["agent", "http", "deliver"]
    assert {v["group"] for v in kinds.values()} == {
        "documents",
        "security",
        "models",
        "output",
        "logic",
    }
    assert {k: v["tone"] for k, v in kinds.items() if v["group"] == "logic"} == {
        "condition": "violet",
        "delay": "amber",
    }
    for reserved in ("templates", "triggers", "connectors"):
        assert client.post("/v1/workflows", json=_invoice(name=reserved)).status_code == 422


def test_a_graph_listed_out_of_order_is_saved_in_run_order(client: TestClient) -> None:
    spec = _graph(
        [
            {"id": "send", "kind": "http", "needs": ["mask"], "params": {"url": "https://x.test"}},
            {"id": "parse", "kind": "parse", "needs": []},
            {"id": "mask", "kind": "anonymize"},
        ]
    )
    saved = client.post("/v1/workflows", json=spec).json()
    # "mask" had no needs: it followed "parse" in the list, and still does.
    assert [(s["id"], s["needs"]) for s in saved["steps"]] == [
        ("parse", []),
        ("mask", ["parse"]),
        ("send", ["mask"]),
    ]
    # A linear spec is stored untouched.
    linear = client.post("/v1/workflows", json=_invoice()).json()
    assert [s["needs"] for s in linear["steps"]] == [None, None, None]
