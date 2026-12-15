"""Workflow assistant routes: POST /v1/workflows/assistant (SSE or JSON) and
GET /v1/workflows/assistant/models."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from docie_bench.platform.workflows import assistant
from docie_bench.platform.workflows.assistant import AssistantError, AssistantRequest
from docie_bench.security import TenantDependency

router = APIRouter(prefix="/v1/workflows/assistant", tags=["Workflows"])


def _error(exc: AssistantError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.body()})


def _frame(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@router.get("/models")
def list_assistant_models(tenant: TenantDependency) -> dict[str, Any]:
    """Local chat deployments (the recommended default flagged) and the
    tenant's frontier options through the privacy gateway."""
    return assistant.list_models(tenant)


@router.post("", response_model=None)
async def workflow_assistant(
    body: AssistantRequest, tenant: TenantDependency
) -> StreamingResponse | JSONResponse:
    """Turn a request (and the canvas's current spec, for an edit) into a
    proposed WorkflowSpec, validated and repaired."""
    try:
        current = assistant.parse_current(body.current_spec)
        model = await assistant.resolve_model(body.model, tenant)
    except AssistantError as exc:
        return _error(exc)
    events = assistant.run(body, model, current)
    if not body.stream:
        result: dict[str, Any] = {"status": []}
        async for event, data in events:
            if event == "status":
                result["status"].append(data)
            elif event != "done":
                result[event] = data
        return JSONResponse(result)

    async def stream() -> AsyncIterator[bytes]:
        async for event, data in events:
            yield _frame(event, data)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
