"""HTTP client for the platform API, with errors an agent can act on."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

BASE_URL_ENV = "ADBI_BASE_URL"
API_KEY_ENV = "ADBI_API_KEY"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 180.0
_ERROR_CHARS = 600


class PlatformError(Exception):
    """A platform call failed; ``str(exc)`` is the message shown to the agent."""


@dataclass(frozen=True)
class PlatformConfig:
    base_url: str
    api_key: str | None
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(cls) -> PlatformConfig:
        base = os.getenv(BASE_URL_ENV, "").strip() or DEFAULT_BASE_URL
        key = os.getenv(API_KEY_ENV, "").strip() or None
        return cls(base_url=base.rstrip("/"), api_key=key)


def caller_api_key(headers: Mapping[str, str] | None) -> str | None:
    """The key the MCP caller sent over HTTP (X-API-Key or Bearer), if any."""
    if not headers:
        return None
    lowered = {k.lower(): v for k, v in headers.items()}
    key = lowered.get("x-api-key", "").strip()
    if key:
        return key
    auth = lowered.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


class PlatformClient:
    """One request scope against the platform API (no state across calls)."""

    def __init__(
        self,
        config: PlatformConfig,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._api_key = api_key or config.api_key
        self._transport = transport

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        data: Mapping[str, str] | None = None,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
        params: Mapping[str, Any] | None = None,
        capability: str,
    ) -> Any:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        url = f"{self.config.base_url}{path}"
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self.config.timeout
            ) as client:
                response = await client.request(
                    method,
                    url,
                    json=json,
                    data=data,
                    files=files,
                    params={k: v for k, v in (params or {}).items() if v is not None},
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise PlatformError(
                f"{capability}: the platform did not answer within "
                f"{self.config.timeout:.0f}s ({method} {path}). Retry later or with smaller input."
            ) from exc
        except httpx.HTTPError as exc:
            raise PlatformError(
                f"{capability}: cannot reach the ADBI platform at {self.config.base_url} "
                f"({exc.__class__.__name__}). Check {BASE_URL_ENV}."
            ) from exc
        return _decode(response, capability=capability, method=method, path=path)


def _decode(response: httpx.Response, *, capability: str, method: str, path: str) -> Any:
    status = response.status_code
    body = _json_or_none(response)
    if status == 202 and _is_loading(body):
        eta = _loading_eta(body)
        wait = f" (about {eta:.0f}s)" if eta else ""
        raise PlatformError(
            f"{capability}: the model is still loading{wait}. Retry the same call shortly."
        )
    if status < 400:
        return body if body is not None else response.text
    detail = _detail(body, response.text)
    if status == 404:
        if detail in {"", "Not Found"}:
            raise PlatformError(
                f"{capability} is not available on this ADBI platform "
                f"({method} {path} returned 404). Call list_capabilities to see what is deployed."
            )
        raise PlatformError(f"{capability}: not found: {detail}")
    if status in (401, 403):
        raise PlatformError(
            f"{capability}: the platform refused the API key (HTTP {status}: {detail}). "
            f"Set {API_KEY_ENV} to a valid key."
        )
    if status == 429:
        retry = response.headers.get("Retry-After")
        after = f" Retry after {retry}s." if retry else ""
        raise PlatformError(f"{capability}: rate limited by the platform.{after}")
    if status in (400, 409, 413, 422):
        raise PlatformError(f"{capability}: invalid request (HTTP {status}): {detail}")
    raise PlatformError(f"{capability}: platform error (HTTP {status}): {detail}")


def _json_or_none(response: httpx.Response) -> Any:
    if not response.content:
        return None
    try:
        return response.json()
    except ValueError:
        return None


def _is_loading(body: Any) -> bool:
    if not isinstance(body, dict):
        return False
    inner = body.get("detail") if isinstance(body.get("detail"), dict) else body
    return isinstance(inner, dict) and inner.get("status") == "loading"


def _loading_eta(body: dict[str, Any]) -> float | None:
    inner = body.get("detail") if isinstance(body.get("detail"), dict) else body
    eta = inner.get("eta_seconds") if isinstance(inner, dict) else None
    return float(eta) if isinstance(eta, (int, float)) else None


def _detail(body: Any, text: str) -> str:
    if isinstance(body, dict):
        if "detail" in body:
            return _flatten(body["detail"])[:_ERROR_CHARS]
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:_ERROR_CHARS]
    return text.strip()[:_ERROR_CHARS]


def _flatten(detail: Any) -> str:
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict) and "msg" in item:
                loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                parts.append(f"{loc}: {item['msg']}" if loc else str(item["msg"]))
            else:
                parts.append(str(item))
        return "; ".join(parts)
    if isinstance(detail, dict):
        message = detail.get("message") or detail.get("error")
        return str(message) if message else str(detail)
    return str(detail)
