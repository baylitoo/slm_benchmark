"""One permission model for every router (#724), introduced in shadow mode.

Each existing gate keeps its own rule and passes its verdict to :func:`decide`
with the permission it guards. ``decide`` also works out what the role model
says. With ``RBAC_MODE=off`` or ``shadow`` (the default) the existing verdict
wins, and ``shadow`` logs every case where the two disagree. With
``RBAC_MODE=enforce`` the role model's verdict wins.

No storage import, no I/O: this runs on the request path of every node,
serving-only ones included.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from docie_bench.security import TenantContext

logger = logging.getLogger(__name__)

RbacMode = Literal["off", "shadow", "enforce"]

#: The permission catalog. ``family:action``; actions are read, write, execute.
PERMISSIONS: frozenset[str] = frozenset(
    {
        "inference:execute",
        "documents:execute",
        "security:execute",
        "batch:read",
        "batch:write",
        "batch:execute",
        "policies:read",
        "policies:write",
        "gateway:read",
        "gateway:write",
        "retention:read",
        "retention:write",
        "retention:execute",
        "audit:read",
        "agents:read",
        "agents:write",
        "evaluators:read",
        "evaluators:write",
        "workflows:read",
        "workflows:write",
        "runs:read",
        "runs:write",
        "runs:execute",
        "connectors:read",
        "connectors:write",
        "connectors:execute",
        "keys:read",
        "keys:write",
        "members:read",
        "members:write",
        "usage:read",
        "fleet:read",
        "fleet:write",
    }
)

_FLEET = frozenset({"fleet:read", "fleet:write"})
_TENANT = PERMISSIONS - {"fleet:write"}

_DATA_PLANE = frozenset({"inference:execute", "documents:execute", "security:execute"})
_READ_DEFINITIONS = frozenset(
    {"agents:read", "evaluators:read", "workflows:read", "policies:read", "fleet:read"}
)

ROLES: dict[str, frozenset[str]] = {
    "owner": _TENANT,
    "admin": _TENANT,
    "builder": _DATA_PLANE
    | _READ_DEFINITIONS
    | {
        "batch:read",
        "batch:write",
        "batch:execute",
        "agents:write",
        "evaluators:write",
        "workflows:write",
        "runs:read",
        "runs:write",
        "runs:execute",
        "connectors:read",
        "connectors:write",
        "connectors:execute",
        "keys:read",
        "keys:write",
        "usage:read",
    },
    "member": _DATA_PLANE
    | _READ_DEFINITIONS
    | {
        "batch:read",
        "batch:write",
        "batch:execute",
        "runs:read",
        "runs:execute",
        "keys:read",
        "keys:write",
        "usage:read",
    },
    "viewer": _READ_DEFINITIONS
    | {"batch:read", "runs:read", "usage:read"},
    "fleet_operator": _FLEET,
}

#: What a Studio-issued key may do until per-key scopes exist: the data plane,
#: its own jobs and runs, and reading definitions. Never settings or fleet writes.
CLIENT_KEY_DEFAULT: frozenset[str] = _DATA_PLANE | {
    "agents:read",
    "evaluators:read",
    "workflows:read",
    "fleet:read",
    "batch:read",
    "batch:execute",
    "runs:read",
    "runs:execute",
    "usage:read",
}


@dataclass(frozen=True)
class Principal:
    """Who is calling, and what the role model lets them do in their tenant."""

    subject: str
    tenant_id: str
    permissions: frozenset[str]


def principal_of(tenant: TenantContext | None) -> Principal:
    """Resolve a request's principal from its authenticated context, in memory.

    The env-configured operator key is owner of every tenant and fleet
    operator. A signed-in user is owner of the tenant equal to their login.
    A Studio-issued key gets the client default. With auth switched off,
    everything is allowed, decided here once instead of per router.
    """
    # Read defensively: a few routes are also called directly, without a context.
    tenant_id = str(getattr(tenant, "tenant_id", "") or "")
    if not getattr(tenant, "authenticated", False):
        return Principal("anonymous", tenant_id, PERMISSIONS)
    if getattr(tenant, "operator", False):
        return Principal(f"operator:{tenant_id}", tenant_id, PERMISSIONS)
    if getattr(tenant, "studio_user", False):
        return Principal(f"user:{tenant_id}", tenant_id, ROLES["owner"])
    key_id = getattr(tenant, "api_key_id", None)
    if key_id:
        return Principal(f"key:{key_id}", tenant_id, CLIENT_KEY_DEFAULT)
    return Principal(f"tenant:{tenant_id}", tenant_id, frozenset())


def allows(tenant: TenantContext | None, permission: str) -> bool:
    if permission not in PERMISSIONS:
        raise ValueError(f"unknown permission {permission!r}")
    return permission in principal_of(tenant).permissions


def mode() -> RbacMode:
    """``enforce`` is reachable only from code (tests) until role bindings land."""
    from docie_bench.settings import get_settings

    return get_settings().rbac_mode


# Disagreements are logged once per (principal, permission, verdict) per window,
# so a polling client cannot flood the log.
_LOG_WINDOW_S = 300.0
_MAX_LOGGED = 4096
_logged: dict[tuple[str, str, bool], float] = {}
_logged_lock = threading.Lock()


def _note_disagreement(principal: Principal, permission: str, legacy: bool, rbac: bool) -> None:
    key = (principal.subject, permission, rbac)
    now = time.monotonic()
    with _logged_lock:
        last = _logged.get(key)
        if last is not None and now - last < _LOG_WINDOW_S:
            return
        if len(_logged) >= _MAX_LOGGED:
            _logged.clear()
        _logged[key] = now
    logger.warning(
        "rbac shadow: %s %s %s (today: %s)",
        principal.subject,
        "would be allowed" if rbac else "would be denied",
        permission,
        "allowed" if legacy else "denied",
    )


def decide(tenant: TenantContext | None, permission: str, *, legacy: bool) -> bool:
    """The verdict a gate enforces, given the verdict of its existing rule.

    ``off`` and ``shadow`` return ``legacy`` unchanged; ``shadow`` logs when the
    role model disagrees. ``enforce`` returns the role model's verdict. Never
    raises on a logging failure.
    """
    current = mode()
    if current == "off":
        return legacy
    rbac = allows(tenant, permission)
    if current == "enforce":
        return rbac
    if rbac != legacy:
        try:
            _note_disagreement(principal_of(tenant), permission, legacy, rbac)
        except Exception:  # noqa: BLE001 - shadow mode must never change a response
            logger.debug("rbac shadow log failed", exc_info=True)
    return legacy
