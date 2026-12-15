"""Install a template: save its WorkflowSpec and register its schemas."""

from __future__ import annotations

import asyncio
import importlib
import inspect
from types import ModuleType
from typing import Any, Literal

from pydantic import BaseModel

from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.templates.models import WorkflowTemplate

DEFINITION_STORE_MODULE = "docie_bench.platform.workflows.definition_store"
_SAVERS = ("create_definition", "save_definition", "create_workflow", "save_workflow", "create")
_GETTERS = ("get_definition", "get_workflow", "load_definition", "get")


class InstallError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


class SchemaInstall(BaseModel):
    name: str
    status: Literal["created", "exists"]


class InstallResult(BaseModel):
    template: str
    workflow: WorkflowSpec
    schemas: list[SchemaInstall]


def _definition_store() -> ModuleType | None:
    try:
        return importlib.import_module(DEFINITION_STORE_MODULE)
    except ImportError:
        return None


def _first_callable(module: ModuleType, names: tuple[str, ...]) -> Any:
    for name in names:
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    return None


def _call(fn: Any, *args: Any) -> Any:
    result = fn(*args)
    if inspect.isawaitable(result):
        return asyncio.run(_await(result))
    return result


async def _await(awaitable: Any) -> Any:
    return await awaitable


def _register_schemas(template: WorkflowTemplate) -> list[SchemaInstall]:
    from docie_bench.studio.dynamic_schemas import (
        DynamicSchemaConflictError,
        DynamicSchemaUnavailableError,
        create_dynamic_schema,
    )

    installed: list[SchemaInstall] = []
    for schema in template.schemas:
        try:
            create_dynamic_schema(schema)
            installed.append(SchemaInstall(name=schema.document_type, status="created"))
        except DynamicSchemaConflictError:
            installed.append(SchemaInstall(name=schema.document_type, status="exists"))
        except DynamicSchemaUnavailableError as exc:
            raise InstallError(503, f"Installing a template needs a database: {exc}") from exc
    return installed


def install_template(template: WorkflowTemplate, name: str | None = None) -> InstallResult:
    """Save the template's workflow (as ``name``) and its schemas.

    Schemas already registered under the same name are kept as they are.
    """
    store = _definition_store()
    save = _first_callable(store, _SAVERS) if store is not None else None
    if store is None or save is None:
        raise InstallError(501, "Workflow definitions are not available on this platform yet")
    spec = template.workflow.model_copy(update={"name": name or template.workflow.name})
    spec = WorkflowSpec.model_validate(spec.model_dump())

    get = _first_callable(store, _GETTERS)
    if get is not None and _call(get, spec.name) is not None:
        raise InstallError(409, f"A workflow named {spec.name!r} already exists")

    schemas = _register_schemas(template)
    try:
        _call(save, spec)
    except Exception as exc:
        kind = type(exc).__name__.lower()
        if "conflict" in kind or "exists" in kind:
            raise InstallError(409, str(exc)) from exc
        if "unavailable" in kind:
            raise InstallError(503, str(exc)) from exc
        raise
    return InstallResult(template=template.id, workflow=spec, schemas=schemas)
