from __future__ import annotations

import importlib
import json
import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docie_bench.api import app
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.templates import TEMPLATES
from docie_bench.platform.workflows.templates.install import DEFINITION_STORE_MODULE
from docie_bench.schemas.dynamic import DynamicFieldSpec, DynamicSchemaSpec, DynamicTemplateBuilder
from docie_bench.storage.db import dispose_engine, init_engine
from docie_bench.studio.dynamic_schemas import get_dynamic_schema

_STEP_REF = re.compile(r"\{\{\s*steps\.([a-z][a-z0-9_]*)\.")
_BARE_REF = re.compile(r"\{\{[^{}]*\}\}")
_INPUT_REF = re.compile(r"\{\{\s*input\.([A-Za-z_][A-Za-z0-9_]*)")

# Param names of the step catalog (platform/workflows/step_catalog.py), used when
# that module is not importable on this branch.
CATALOG_PARAMS: dict[str, tuple[set[str], set[str]]] = {
    "parse": ({"strategy", "document"}, set()),
    "chunk": ({"strategy", "size", "overlap", "input"}, set()),
    "embed": ({"model", "input"}, {"model"}),
    "extract": ({"schema", "model", "input"}, {"schema", "model"}),
    "pii_detect": ({"entity_types", "input"}, set()),
    "anonymize": ({"operators", "reversible", "input"}, set()),
    "guardrails": ({"checks", "input"}, set()),
    "chat": ({"model", "prompt"}, {"model", "prompt"}),
    "agent": ({"name", "input"}, {"name"}),
    "http": ({"url", "method", "body"}, {"url"}),
}


def _catalog_errors(spec: WorkflowSpec) -> list[str]:
    try:
        validation = importlib.import_module("docie_bench.platform.workflows.validation")
    except ImportError:
        errors = []
        for step in spec.steps:
            known, required = CATALOG_PARAMS[step.kind]
            errors += [f"{step.id}.{k}: unknown" for k in set(step.params) - known]
            errors += [f"{step.id}.{k}: required" for k in required if not step.params.get(k)]
        return errors
    _, report = validation.validate_workflow(spec.model_dump())
    return [f"{e.path}: {e.message}" for e in report.errors]


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _wrap(fields: list[DynamicFieldSpec], plain: dict[str, Any]) -> dict[str, Any]:
    """Plain sample values -> the evidence-wrapped shape extraction returns."""
    by_name = {f.name: f for f in fields}
    out: dict[str, Any] = {}
    for key, value in plain.items():
        spec = by_name[key]
        if spec.type == "object":
            out[key] = _wrap(spec.fields, value)
        elif spec.type == "list":
            out[key] = [_wrap(spec.fields, item) for item in value]
        elif spec.type == "money":
            out[key] = value
        else:
            out[key] = {"value": value}
    return out


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.id)
def test_every_template_is_a_runnable_workflow(template: Any) -> None:
    spec = WorkflowSpec.model_validate(template.workflow.model_dump())
    assert spec.name == template.id
    assert _catalog_errors(spec) == []
    schema_types = {s.document_type for s in template.schemas}
    for schema in template.schemas:
        DynamicTemplateBuilder.build_model(DynamicSchemaSpec.model_validate(schema.model_dump()))

    inputs = {i.name for i in template.inputs}
    seen: set[str] = set()
    for step in spec.steps:
        for text in _strings(step.params):
            assert set(_STEP_REF.findall(text)) <= seen, f"{step.id} references a later step"
            assert set(_INPUT_REF.findall(text)) <= inputs, f"{step.id} uses an undeclared input"
        if step.kind == "chat":
            # A bare template renders to a dict, which the chat runner str()s.
            assert not _BARE_REF.fullmatch(step.params["prompt"].strip()), step.id
        if step.kind == "extract":
            inline = DynamicSchemaSpec.model_validate(json.loads(step.params["schema"]))
            assert inline.document_type in schema_types
        seen.add(step.id)

    sample_schema = next(
        s for s in template.schemas if set(template.sample_output) <= {f.name for f in s.fields}
    )
    model = DynamicTemplateBuilder.build_model(sample_schema)
    model.model_validate(
        {
            "document_type": sample_schema.document_type,
            **_wrap(sample_schema.fields, template.sample_output),
        }
    )


def test_gallery_lists_and_filters_templates() -> None:
    client = TestClient(app)
    listed = client.get("/v1/workflows/templates").json()
    assert len(listed) >= 10
    assert {"invoice-intake", "kyc-onboarding", "gdpr-dsar"} <= {t["id"] for t in listed}
    hr = client.get("/v1/workflows/templates", params={"industry": "hr"}).json()
    assert [t["id"] for t in hr] == ["cv-parsing-anonymized"]
    detail = client.get("/v1/workflows/templates/invoice-intake").json()
    parse, extract = detail["workflow"]["steps"][:2]
    assert parse["params"]["document"] == "{{input.file}}"
    assert extract["params"]["model"] == "nuextract3"
    assert extract["params"]["input"] == "{{steps.parse.output}}"
    assert client.get("/v1/workflows/templates/nope").status_code == 404


def test_install_is_501_without_a_definitions_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, DEFINITION_STORE_MODULE, None)  # type: ignore[arg-type]
    response = TestClient(app).post("/v1/workflows/templates/invoice-intake/install")
    assert response.status_code == 501


def test_install_saves_the_workflow_and_registers_schemas(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    saved: dict[str, WorkflowSpec] = {}
    store = types.ModuleType(DEFINITION_STORE_MODULE)
    store.get_definition = saved.get  # type: ignore[attr-defined]
    store.create_definition = lambda spec: saved.setdefault(spec.name, spec)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, DEFINITION_STORE_MODULE, store)
    init_engine(f"sqlite:///{tmp_path / 'templates.db'}")
    try:
        client = TestClient(app)
        first = client.post("/v1/workflows/templates/po-matching/install")
        assert first.status_code == 201, first.text
        assert first.json()["schemas"] == [
            {"name": "supplier_invoice", "status": "created"},
            {"name": "purchase_order", "status": "created"},
        ]
        assert saved["po-matching"].steps[-1].kind == "chat"
        assert get_dynamic_schema("purchase_order") is not None

        again = client.post("/v1/workflows/templates/po-matching/install")
        assert again.status_code == 409
        renamed = client.post(
            "/v1/workflows/templates/invoice-intake/install", json={"name": "ap-invoices"}
        )
        assert renamed.status_code == 201
        assert renamed.json()["schemas"] == [{"name": "supplier_invoice", "status": "exists"}]
        assert "ap-invoices" in saved
    finally:
        dispose_engine()
