"""Route-level permission gates (#724): coverage of mutating routes, shadow and enforce."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from docie_bench import authz
from docie_bench.agents.api import router as agents_router
from docie_bench.permissions import require
from docie_bench.platform.router import platform_router
from docie_bench.security import TenantContext, tenant_guard

CLIENT = TenantContext("acme", authenticated=True, api_key_id="k1")
USER = TenantContext("alice", authenticated=True, studio_user=True)

# Mutating routes whose own handler already decides (authz.decide inside), or
# that change nothing stored: validation, previews, data-plane processing.
OWN_CHECK_OR_READ_ONLY = {
    "/v1/workflows/validate",
    "/v1/workflows/schedules/preview",
    "/v1/workflows/assistant",
    "/v1/agents/chat/completions",
    "/v1/agents/{name}/chat/completions",
}
GATED_PREFIXES = ("/v1/workflows", "/v1/agents", "/v1/documents/batches")


def _require_dependencies(route: APIRoute) -> list[str]:
    names = []
    for dep in route.dependant.dependencies:
        call = dep.call
        if getattr(call, "__qualname__", "").startswith("require."):
            names.append(call.__qualname__)
    return names


def _walk(router):
    # Included routers are mounted lazily (no prefixes are used here).
    for route in router.routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from _walk(route.original_router)


def _mutating_routes() -> list[APIRoute]:
    routes = [*_walk(platform_router), *_walk(agents_router)]
    assert len(routes) > 50
    return [
        r
        for r in routes
        if isinstance(r, APIRoute)
        and r.methods & {"POST", "PUT", "PATCH", "DELETE"}
        and r.path.startswith(GATED_PREFIXES)
    ]


def test_every_definition_and_execution_write_carries_a_permission():
    from docie_bench.platform.workflows import triggers_api

    triggers = {r.path for r in triggers_api.router.routes if isinstance(r, APIRoute)}
    missing = [
        f"{sorted(r.methods)[0]} {r.path}"
        for r in _mutating_routes()
        if r.path not in OWN_CHECK_OR_READ_ONLY
        and r.path not in triggers  # gated by triggers_api._require_manager
        and not _require_dependencies(r)
    ]
    assert missing == []


def _app(monkeypatch, tenant: TenantContext, mode: str) -> TestClient:
    monkeypatch.setattr(authz, "mode", lambda: mode)
    app = FastAPI()

    @app.post("/thing", dependencies=[require("workflows:write")])
    def write() -> dict[str, bool]:
        return {"ok": True}

    app.dependency_overrides[tenant_guard] = lambda: tenant
    return TestClient(app)


def test_shadow_keeps_any_valid_key_and_logs_the_disagreement(monkeypatch, caplog):
    authz._logged.clear()
    with caplog.at_level("WARNING", logger=authz.logger.name):
        response = _app(monkeypatch, CLIENT, "shadow").post("/thing")
    assert response.status_code == 200
    assert "would be denied workflows:write" in caplog.text


@pytest.mark.parametrize(("tenant", "status"), [(CLIENT, 403), (USER, 200)])
def test_enforce_applies_the_role_model(monkeypatch, tenant, status):
    assert _app(monkeypatch, tenant, "enforce").post("/thing").status_code == status


def test_an_unknown_permission_fails_at_import_time():
    with pytest.raises(ValueError, match="unknown permission"):
        require("workflow:write")
