from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

BASE = "https://adbi.test"
KEY = "sk-test-123"

EXTRACTION = {
    "request_id": "req_1",
    "schema_name": "invoice",
    "model_profile": "nuextract3",
    "document_hash": "abc",
    "result": {
        "invoice_number": {"value": "INV-42", "evidence_ids": ["b1"], "confidence": 0.97},
        "total": {"amount": "120.50", "currency": "EUR", "evidence_ids": [], "confidence": 0.9},
    },
    "validation": {"valid": True, "errors": [], "warnings": []},
    "usage": {"prompt_tokens": 900, "completion_tokens": 80, "total_tokens": 980},
    "latency_ms": 1830,
}


class Recorder:
    """A MockTransport handler: queued responses per (method, path), records every request."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], list[Callable[[httpx.Request], httpx.Response]]] = {}
        self.requests: list[httpx.Request] = []

    def add(self, method: str, path: str, *responses: Any) -> None:
        handlers = self.routes.setdefault((method, path), [])
        for r in responses:
            handlers.append(r if callable(r) else (lambda _req, r=r: r))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handlers = self.routes.get((request.method, request.url.path))
        if not handlers:
            return httpx.Response(404, json={"detail": f"no mock for {request.url.path}"})
        return handlers.pop(0)(request) if len(handlers) > 1 else handlers[0](request)

    def calls(self, method: str, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == method and r.url.path == path]

    @staticmethod
    def body(request: httpx.Request) -> Any:
        return json.loads(request.content)


@pytest.fixture
def mock() -> Recorder:
    return Recorder()


def sse_body(*frames: Any, split: int = 7) -> list[bytes]:
    """SSE frames as raw byte chunks cut every ``split`` bytes, mid-line on purpose."""
    raw = b""
    for frame in frames:
        if isinstance(frame, bytes):
            raw += frame
        else:
            raw += f"data: {json.dumps(frame)}\n\n".encode()
    raw += b"data: [DONE]\n\n"
    return [raw[i : i + split] for i in range(0, len(raw), split)]


class _AsyncChunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        for chunk in self.chunks:
            yield chunk


def sse_response(chunks: list[bytes], *, is_async: bool = False) -> httpx.Response:
    headers = {"content-type": "text/event-stream"}
    if is_async:
        return httpx.Response(200, headers=headers, stream=_AsyncChunks(chunks))
    return httpx.Response(200, headers=headers, content=iter(chunks))
