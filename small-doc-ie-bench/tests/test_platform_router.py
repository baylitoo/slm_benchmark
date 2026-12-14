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
