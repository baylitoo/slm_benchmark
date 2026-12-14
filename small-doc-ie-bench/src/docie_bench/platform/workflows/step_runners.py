"""One runner per step kind, each calling the platform's own HTTP API.

Calls go in-process (httpx ASGI transport against ``docie_bench.api.app``)
unless ``DOCIE_WORKFLOW_API_BASE_URL`` points at a running API. Requests carry
``DOCIE_WORKFLOW_API_KEY``, else the first configured ``API_KEYS`` key, so the
tenant guard admits them when auth is on. ``http`` steps are real outbound
webhooks.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import httpx

from docie_bench.platform.workflows.executor import Runners, StepError, StepRunner

# Step kind -> POST route on the platform API.
PLATFORM_ROUTES: dict[str, str] = {
    "parse": "/v1/documents/parse",
    "chunk": "/v1/documents/chunk",
    "embed": "/v1/documents/embed",
    "pii_detect": "/v1/security/pii/detect",
    "anonymize": "/v1/security/anonymize",
    "guardrails": "/v1/security/guardrails/check",
    "extract": "/v1/extract/text",
    "chat": "/v1/chat/completions",
}
_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
_HTTP_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def _service_key() -> str | None:
    explicit = os.getenv("DOCIE_WORKFLOW_API_KEY", "").strip()
    if explicit:
        return explicit
    from docie_bench.security import parse_api_keys
    from docie_bench.settings import get_settings

    keys = parse_api_keys(get_settings().api_keys.get_secret_value())
    return next(iter(keys), None)


def platform_client() -> httpx.AsyncClient:
    headers = {}
    key = _service_key()
    if key:
        headers["x-api-key"] = key
    base_url = os.getenv("DOCIE_WORKFLOW_API_BASE_URL", "").strip()
    if base_url:
        return httpx.AsyncClient(base_url=base_url, headers=headers, timeout=_TIMEOUT)
    from docie_bench.api import app

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://platform.internal",
        headers=headers,
        timeout=_TIMEOUT,
    )


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or response.reason_phrase
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("error") or body
        if isinstance(detail, dict):
            detail = detail.get("message") or detail
        return str(detail)[:500]
    return str(body)[:500]


def _json_or_text(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _check(response: httpx.Response, label: str) -> Any:
    if response.status_code in (404, 405, 501) and not response.headers.get("X-Docie-Error"):
        raise StepError(f"{label} is not available on this platform (HTTP {response.status_code})")
    if response.status_code >= 400:
        raise StepError(f"{label} failed (HTTP {response.status_code}): {_detail(response)}")
    return _json_or_text(response)


def _as_messages(params: dict[str, Any]) -> dict[str, Any]:
    """``prompt`` (+ optional ``system``) shorthand for ``messages``; never streams."""
    body = {k: v for k, v in params.items() if k not in {"prompt", "system", "agent"}}
    if "messages" not in body and "prompt" in params:
        messages = []
        if params.get("system"):
            messages.append({"role": "system", "content": str(params["system"])})
        prompt = params["prompt"]
        content = prompt if isinstance(prompt, str) else str(prompt)
        messages.append({"role": "user", "content": content})
        body["messages"] = messages
    body["stream"] = False
    return body


def _with_text(completion: Any) -> Any:
    """Expose ``choices[0].message.content`` as ``text`` for later templates."""
    if isinstance(completion, dict):
        try:
            text = completion["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return completion
        return {**completion, "text": text}
    return completion


ClientFactory = Callable[[], httpx.AsyncClient]


def build_runners(
    client_factory: ClientFactory = platform_client,
    webhook_client_factory: ClientFactory | None = None,
) -> Runners:
    def post(kind: str) -> StepRunner:
        path = PLATFORM_ROUTES[kind]

        async def run(params: dict[str, Any]) -> Any:
            async with client_factory() as client:
                return _check(await client.post(path, json=params), f"{kind} ({path})")

        return run

    async def chat(params: dict[str, Any]) -> Any:
        if not params.get("model"):
            raise StepError("chat step needs a 'model' (a deployment or profile name)")
        async with client_factory() as client:
            response = await client.post(PLATFORM_ROUTES["chat"], json=_as_messages(params))
        return _with_text(_check(response, "chat"))

    async def agent(params: dict[str, Any]) -> Any:
        name = str(params.get("agent") or "").strip()
        if not name:
            raise StepError("agent step needs an 'agent' name")
        path = f"/v1/agents/{name}/chat/completions"
        body = {"model": name, **_as_messages(params)}
        async with client_factory() as client:
            response = await client.post(path, json=body)
        return _with_text(_check(response, f"agent '{name}'"))

    async def webhook(params: dict[str, Any]) -> Any:
        url = str(params.get("url") or "")
        if not url.startswith(("http://", "https://")):
            raise StepError("http step needs an absolute 'url' (http:// or https://)")
        method = str(params.get("method") or "POST").upper()
        if method not in _HTTP_METHODS:
            raise StepError(f"http step: unsupported method {method}")
        headers = {str(k): str(v) for k, v in (params.get("headers") or {}).items()}
        factory = webhook_client_factory or (lambda: httpx.AsyncClient(timeout=_TIMEOUT))
        async with factory() as client:
            response = await client.request(
                method,
                url,
                headers=headers,
                json=params.get("body") if method != "GET" else None,
                params=params.get("query"),
            )
        if response.status_code >= 400:
            raise StepError(
                f"{method} {url} returned HTTP {response.status_code}: {_detail(response)}"
            )
        return {"status_code": response.status_code, "body": _json_or_text(response)}

    runners: dict[str, StepRunner] = {
        kind: post(kind) for kind in PLATFORM_ROUTES if kind != "chat"
    }
    runners.update(chat=chat, agent=agent, http=webhook)
    return runners
