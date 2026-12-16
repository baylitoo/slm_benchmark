"""Route-level permission gates on top of :mod:`docie_bench.authz` (#724)."""

# No ``from __future__ import annotations``: FastAPI must evaluate the
# ``Depends(guard)`` annotation, and ``guard`` is a closure variable.
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Depends, HTTPException

from docie_bench import authz
from docie_bench.security import TenantContext, tenant_guard


def require(permission: str, *, guard: Callable[..., Any] = tenant_guard) -> Any:
    """A route dependency checking ``permission`` for the caller.

    The route's existing rule is "any valid key", so ``off`` and ``shadow``
    keep it (shadow logs where the role model would refuse); ``enforce``
    answers 403. ``guard`` is the dependency the router already authenticates
    with, so the caller is resolved once per request.
    """
    if permission not in authz.PERMISSIONS:
        raise ValueError(f"unknown permission {permission!r}")

    def check(tenant: Annotated[TenantContext, Depends(guard)]) -> None:
        if not authz.decide(tenant, permission, legacy=True):
            raise HTTPException(status_code=403, detail=f"requires the {permission} permission")

    return Depends(check)
