import re

from fastapi.testclient import TestClient

from docie_bench.api import app
from docie_bench.platform.workflows.contracts import WorkflowSpec


def test_platform_products_lists_the_four_product_lines() -> None:
    client = TestClient(app)
    response = client.get("/v1/platform/products")
    assert response.status_code == 200
    assert [p["id"] for p in response.json()] == ["inference", "documents", "security", "workflows"]


def test_workflow_spec_rejects_unknown_step_kind() -> None:
    ok = WorkflowSpec(name="invoice-intake", steps=[{"id": "parse", "kind": "parse"}])
    assert ok.steps[0].kind == "parse"
    try:
        WorkflowSpec(name="bad", steps=[{"id": "x", "kind": "teleport"}])
    except ValueError:
        return
    raise AssertionError("unknown step kind accepted")


def test_static_workflow_paths_mount_before_the_definition_catch_all() -> None:
    paths = [getattr(r, "path", "") for r in app.routes]
    catch_all = [i for i, p in enumerate(paths) if re.fullmatch(r"/v1/workflows/\{[^/]+\}", p)]
    static = [
        i
        for i, p in enumerate(paths)
        if p in ("/v1/workflows/runs", "/v1/workflows/schedules", "/v1/workflows/steps")
    ]
    if catch_all and static:
        assert max(static) < min(catch_all)


def test_workflow_spec_keeps_graph_edges_and_canvas_layout() -> None:
    spec = WorkflowSpec(
        name="branching",
        steps=[
            {"id": "parse", "kind": "parse", "needs": []},
            {"id": "pii", "kind": "pii_detect", "needs": ["parse"]},
            {"id": "sum", "kind": "chat", "needs": ["parse"], "when": "{{input.summarize}}"},
        ],
        layout={"nodes": {"parse": {"x": 0, "y": 0}}},
    )
    dumped = spec.model_dump()
    assert dumped["steps"][2]["needs"] == ["parse"]
    assert dumped["layout"]["nodes"]["parse"] == {"x": 0, "y": 0}
