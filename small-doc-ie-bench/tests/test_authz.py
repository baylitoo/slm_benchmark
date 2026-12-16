from __future__ import annotations

import logging

import pytest
from fastapi import HTTPException

from docie_bench import authz
from docie_bench.inngest import serving_api
from docie_bench.inngest.studio_api import api_keys, evaluators
from docie_bench.platform.security import gateway_api, policies_api, retention_api
from docie_bench.platform.workflows import triggers_api
from docie_bench.security import TenantContext

ENV_KEY = TenantContext("acme", authenticated=True, operator=True)
USER = TenantContext("alice", authenticated=True, studio_user=True)
CLIENT = TenantContext("acme", authenticated=True, api_key_id="k1")
AUTH_OFF = TenantContext("10.0.0.1", authenticated=False)
ACTORS = {"env_key": ENV_KEY, "user": USER, "client_key": CLIENT, "auth_off": AUTH_OFF}

# Who each gate admitted before the role model existed: shadow mode must keep it.
GATES = {
    "keys": (api_keys._require_key_management, {"env_key", "user"}),
    "evaluators": (evaluators._require_manager, {"env_key", "user", "auth_off"}),
    "policies": (policies_api._require_manage, {"env_key", "user", "auth_off"}),
    "retention": (retention_api._require_operator, {"env_key"}),
    "triggers": (triggers_api._require_manager, {"env_key", "user", "auth_off"}),
    "gateway": (gateway_api._require_manage, {"env_key", "user", "auth_off"}),
    "fleet": (serving_api._require_fleet_manager, {"env_key", "user", "auth_off"}),
}


def _admitted(gate, tenant: TenantContext) -> bool:
    try:
        gate(tenant)
    except HTTPException as exc:
        return exc.status_code != 403
    return True


@pytest.mark.parametrize("mode", ["off", "shadow"])
@pytest.mark.parametrize("gate_name", sorted(GATES))
def test_off_and_shadow_keep_every_existing_verdict(monkeypatch, mode, gate_name):
    monkeypatch.setattr(authz, "mode", lambda: mode)
    gate, admitted = GATES[gate_name]
    for actor, tenant in ACTORS.items():
        assert _admitted(gate, tenant) == (actor in admitted), (gate_name, actor)


def test_enforce_applies_the_role_model(monkeypatch):
    monkeypatch.setattr(authz, "mode", lambda: "enforce")
    keys, _ = GATES["keys"]
    fleet, _ = GATES["fleet"]
    retention, _ = GATES["retention"]
    assert not _admitted(keys, CLIENT)
    assert _admitted(keys, USER)
    # Fleet changes are the fleet operator's alone; a signed-in user owns a tenant, not the fleet.
    assert not _admitted(fleet, USER)
    assert _admitted(fleet, ENV_KEY)
    # Retention moves from "env key only" to the tenant's owner.
    assert _admitted(retention, USER)
    assert not _admitted(retention, CLIENT)


def test_shadow_logs_a_disagreement_once(monkeypatch, caplog):
    monkeypatch.setattr(authz, "mode", lambda: "shadow")
    authz._logged.clear()
    with caplog.at_level(logging.WARNING, logger="docie_bench.authz"):
        for _ in range(3):
            assert authz.decide(USER, "fleet:write", legacy=True) is True
        assert authz.decide(USER, "keys:write", legacy=True) is True
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["rbac shadow: user:alice would be denied fleet:write (today: allowed)"]


def test_client_key_default_stays_off_settings_and_fleet_writes():
    granted = authz.principal_of(CLIENT).permissions
    assert {"inference:execute", "documents:execute", "security:execute"} <= granted
    assert not granted & {
        "keys:write",
        "members:write",
        "policies:read",
        "policies:write",
        "fleet:write",
        "agents:write",
        "workflows:write",
    }


def test_roles_only_name_catalog_permissions():
    for role, granted in authz.ROLES.items():
        assert granted <= authz.PERMISSIONS, role
    assert authz.CLIENT_KEY_DEFAULT <= authz.PERMISSIONS
    with pytest.raises(ValueError, match="unknown permission"):
        authz.allows(USER, "keys:delete")
