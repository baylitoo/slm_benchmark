"""``enforce_policy(kind)``: the FastAPI dependency other surfaces call.

Usage on a route::

    @router.post("/v1/chat/completions")
    async def chat(body: ..., policy: Annotated[PolicyEnforcer, Depends(enforce_policy("chat"))]):
        decision = await policy.check(prompt_text, model=body.model)
        text = decision.output_text or prompt_text

``check`` raises 403 on a block, so the route only ever sees allow/flag.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx
from fastapi import HTTPException

from docie_bench.platform.security.policy_engine import (
    Decision,
    MatchedBy,
    ProfileResolver,
    StoredPolicy,
    evaluate_with_guard,
)
from docie_bench.platform.security.policy_store import resolve_policy
from docie_bench.security import TenantDependency


class PolicyEnforcer:
    def __init__(
        self,
        policy: StoredPolicy | None,
        matched_by: MatchedBy | None,
        *,
        surface: str,
        resolve: ProfileResolver | None = None,
    ) -> None:
        self.policy = policy
        self.matched_by = matched_by
        self.surface = surface
        self._resolve = resolve

    async def evaluate(
        self, text: str, *, model: str | None = None, http_client: httpx.AsyncClient | None = None
    ) -> Decision:
        if http_client is not None:
            return await self._run(text, model, http_client)
        async with httpx.AsyncClient() as client:
            return await self._run(text, model, client)

    async def _run(self, text: str, model: str | None, client: httpx.AsyncClient) -> Decision:
        return await evaluate_with_guard(
            self.policy,
            text,
            model=model,
            surface=self.surface,
            matched_by=self.matched_by,
            http_client=client,
            resolve=self._resolve,
        )

    async def check(
        self, text: str, *, model: str | None = None, http_client: httpx.AsyncClient | None = None
    ) -> Decision:
        """Evaluate and raise 403 ``policy_blocked`` on a block."""
        decision = await self.evaluate(text, model=model, http_client=http_client)
        if decision.action == "block":
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "policy_blocked",
                    "policy": decision.policy,
                    "findings": [f.model_dump() for f in decision.findings if f.action == "block"],
                },
            )
        return decision


def enforce_policy(kind: str) -> Callable[..., PolicyEnforcer]:
    """Dependency factory: resolve the caller's policy for surface ``kind``."""

    def dependency(tenant: TenantDependency) -> PolicyEnforcer:
        try:
            resolved = resolve_policy(
                tenant_id=tenant.tenant_id, key_id=tenant.api_key_id, surface=kind
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on any store error
            raise HTTPException(
                status_code=503, detail="security policy store is unavailable"
            ) from exc
        if resolved is None:
            return PolicyEnforcer(None, None, surface=kind)
        policy, matched_by = resolved
        return PolicyEnforcer(policy, matched_by, surface=kind)

    return dependency
