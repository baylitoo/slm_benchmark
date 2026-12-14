"""Sync and async executors for ``Call`` specs: auth, retries, error mapping, SSE."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, TypeVar

import httpx
from pydantic import ValidationError

from ._core import DEFAULT_TIMEOUT, RETRYABLE_STATUSES, Call, SSEDecoder, backoff_delay, is_done
from ._errors import (
    AdbiError,
    APIConnectionError,
    APITimeoutError,
    ResponseValidationError,
    error_from_response,
    retry_after_seconds,
)

T = TypeVar("T")

__version__ = "0.1.0"


def _settings(base_url: str | None, api_key: str | None) -> tuple[str, dict[str, str]]:
    url = base_url or os.environ.get("ADBI_BASE_URL")
    if not url:
        raise AdbiError("base_url is required (or set ADBI_BASE_URL)")
    key = api_key if api_key is not None else os.environ.get("ADBI_API_KEY")
    headers = {"User-Agent": f"adbi-platform-python/{__version__}", "Accept": "application/json"}
    if key:
        headers["X-API-Key"] = key
    return url.rstrip("/"), headers


def _decode(call: Call[T], body: Any, status: int | None = None) -> T:
    try:
        return call.parse(body)
    except ValidationError as exc:
        raise ResponseValidationError(
            f"unexpected response shape from {call.method} {call.path}: {exc}",
            status_code=status,
            body=body,
        ) from exc


def _parse(call: Call[T], response: httpx.Response) -> T:
    error = error_from_response(response)
    if error is not None:
        raise error
    if not response.content:
        return _decode(call, None, response.status_code)
    try:
        body = response.json()
    except ValueError as exc:
        raise AdbiError(
            f"expected JSON from {call.method} {call.path}, got {response.text[:200]!r}",
            status_code=response.status_code,
        ) from exc
    return _decode(call, body, response.status_code)


class SyncHTTP:
    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int,
        retry_backoff: float,
        transport: httpx.BaseTransport | None,
        headers: dict[str, str] | None,
    ) -> None:
        url, default_headers = _settings(base_url, api_key)
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.client = httpx.Client(
            base_url=url,
            headers={**default_headers, **(headers or {})},
            timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
            transport=transport,
        )

    def run(self, call: Call[T]) -> T:
        attempt = 0
        while True:
            try:
                response = self.client.request(call.method, call.path, **call.request_kwargs())
            except httpx.TimeoutException as exc:
                raise APITimeoutError(f"{call.method} {call.path} timed out") from exc
            except httpx.TransportError as exc:
                if call.retry and attempt < self.max_retries:
                    time.sleep(backoff_delay(attempt, self.retry_backoff))
                    attempt += 1
                    continue
                raise APIConnectionError(f"{call.method} {call.path}: {exc}") from exc
            if (
                call.retry
                and response.status_code in RETRYABLE_STATUSES
                and attempt < self.max_retries
            ):
                delay = backoff_delay(attempt, self.retry_backoff, retry_after_seconds(response))
                response.close()
                time.sleep(delay)
                attempt += 1
                continue
            return _parse(call, response)

    def stream(self, call: Call[Any]) -> Iterator[Any]:
        try:
            with self.client.stream(call.method, call.path, **call.request_kwargs()) as response:
                if response.status_code >= 400 or response.status_code == 202:
                    response.read()
                    error = error_from_response(response)
                    if error is not None:
                        raise error
                decoder = SSEDecoder()
                for line in response.iter_lines():
                    event = decoder.feed(line)
                    if is_done(event):
                        return
                    if event is not None:
                        yield _decode(call, event)
                tail = decoder.close()
                if tail is not None and not is_done(tail):
                    yield _decode(call, tail)
        except httpx.TimeoutException as exc:
            raise APITimeoutError(f"{call.method} {call.path} timed out") from exc
        except httpx.TransportError as exc:
            raise APIConnectionError(f"{call.method} {call.path}: {exc}") from exc

    def close(self) -> None:
        self.client.close()


class AsyncHTTP:
    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int,
        retry_backoff: float,
        transport: httpx.AsyncBaseTransport | None,
        headers: dict[str, str] | None,
    ) -> None:
        url, default_headers = _settings(base_url, api_key)
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.client = httpx.AsyncClient(
            base_url=url,
            headers={**default_headers, **(headers or {})},
            timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
            transport=transport,
        )

    async def run(self, call: Call[T]) -> T:
        attempt = 0
        while True:
            try:
                response = await self.client.request(
                    call.method, call.path, **call.request_kwargs()
                )
            except httpx.TimeoutException as exc:
                raise APITimeoutError(f"{call.method} {call.path} timed out") from exc
            except httpx.TransportError as exc:
                if call.retry and attempt < self.max_retries:
                    await asyncio.sleep(backoff_delay(attempt, self.retry_backoff))
                    attempt += 1
                    continue
                raise APIConnectionError(f"{call.method} {call.path}: {exc}") from exc
            if (
                call.retry
                and response.status_code in RETRYABLE_STATUSES
                and attempt < self.max_retries
            ):
                delay = backoff_delay(attempt, self.retry_backoff, retry_after_seconds(response))
                await response.aclose()
                await asyncio.sleep(delay)
                attempt += 1
                continue
            return _parse(call, response)

    async def stream(self, call: Call[Any]) -> AsyncIterator[Any]:
        try:
            async with self.client.stream(
                call.method, call.path, **call.request_kwargs()
            ) as response:
                if response.status_code >= 400 or response.status_code == 202:
                    await response.aread()
                    error = error_from_response(response)
                    if error is not None:
                        raise error
                decoder = SSEDecoder()
                async for line in response.aiter_lines():
                    event = decoder.feed(line)
                    if is_done(event):
                        return
                    if event is not None:
                        yield _decode(call, event)
                tail = decoder.close()
                if tail is not None and not is_done(tail):
                    yield _decode(call, tail)
        except httpx.TimeoutException as exc:
            raise APITimeoutError(f"{call.method} {call.path} timed out") from exc
        except httpx.TransportError as exc:
            raise APIConnectionError(f"{call.method} {call.path}: {exc}") from exc

    async def aclose(self) -> None:
        await self.client.aclose()
