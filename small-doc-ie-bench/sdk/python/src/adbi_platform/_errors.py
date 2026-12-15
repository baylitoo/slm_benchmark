"""Exception hierarchy. Every error raised by the SDK is an ``AdbiError``."""

from __future__ import annotations

from typing import Any

import httpx


class AdbiError(Exception):
    """Base class for every SDK error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: Any = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail
        self.body = body

    def __str__(self) -> str:
        if self.status_code is None:
            return self.message
        return f"[{self.status_code}] {self.message}"


class APIConnectionError(AdbiError):
    """The server could not be reached."""


class APITimeoutError(APIConnectionError):
    """The request timed out."""


class APIStatusError(AdbiError):
    """The server answered with an error status."""


class InvalidRequestError(APIStatusError):
    """400 / 413 / 422: the request was rejected as invalid."""


class AuthenticationError(APIStatusError):
    """401: missing or wrong API key."""


class PermissionDeniedError(APIStatusError):
    """403: the key is valid but not allowed to do this."""


class NotFoundError(APIStatusError):
    """404: unknown model, schema, workflow, run..."""


class ConflictError(APIStatusError):
    """409: the resource already exists or is not ready."""


class RateLimitError(APIStatusError):
    """429: rate limit, concurrency limit or quota exceeded."""

    def __init__(self, message: str, *, retry_after: float | None = None, **kw: Any) -> None:
        super().__init__(message, **kw)
        self.retry_after = retry_after


class ServerError(APIStatusError):
    """5xx: the server or an upstream model failed."""


class ModelLoadingError(APIStatusError):
    """202: the model is cold and is being loaded; retry after ``eta_seconds``."""

    def __init__(
        self,
        message: str,
        *,
        deployment: str | None = None,
        eta_seconds: float | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(message, **kw)
        self.deployment = deployment
        self.eta_seconds = eta_seconds


class ResponseValidationError(AdbiError):
    """The server answered with a body this SDK version cannot read."""


class StreamError(AdbiError):
    """The server reported an error inside an event stream."""

    def __init__(self, message: str, *, error_type: str | None = None, code: str | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.code = code


def retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _message_and_detail(body: Any, response: httpx.Response) -> tuple[str, Any]:
    if isinstance(body, dict):
        if "detail" in body:
            detail = body["detail"]
            if isinstance(detail, str):
                return detail, detail
            if isinstance(detail, dict) and isinstance(detail.get("message"), str):
                return detail["message"], detail
            if isinstance(detail, list):
                parts = []
                for item in detail:
                    if isinstance(item, dict):
                        loc = ".".join(str(p) for p in item.get("loc", []))
                        parts.append(f"{loc}: {item.get('msg', item)}" if loc else str(item))
                    else:
                        parts.append(str(item))
                return "; ".join(parts) or "invalid request", detail
            return str(detail), detail
        error = body.get("error")
        if isinstance(error, dict) and "message" in error:
            return str(error["message"]), error
        if isinstance(error, str):
            return error, error
        if isinstance(body.get("message"), str):
            return body["message"], body
    text = response.text.strip()
    return text[:500] or response.reason_phrase or f"HTTP {response.status_code}", body


def _loading_payload(body: Any) -> dict[str, Any] | None:
    if isinstance(body, dict):
        if body.get("status") == "loading":
            return body
        detail = body.get("detail")
        if isinstance(detail, dict) and detail.get("status") == "loading":
            return detail
    return None


def error_from_response(response: httpx.Response) -> AdbiError | None:
    """The error a response stands for, or ``None`` when it is a success."""
    status = response.status_code
    if status < 400 and status != 202:
        return None
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if status == 202:
        loading = _loading_payload(body)
        if loading is None:
            return None
        eta = loading.get("eta_seconds")
        return ModelLoadingError(
            str(loading.get("message") or "model is loading"),
            status_code=status,
            detail=loading,
            body=body,
            deployment=loading.get("deployment"),
            eta_seconds=float(eta) if isinstance(eta, int | float) else None,
        )
    message, detail = _message_and_detail(body, response)
    kw: dict[str, Any] = {"status_code": status, "detail": detail, "body": body}
    if status == 429:
        return RateLimitError(message, retry_after=retry_after_seconds(response), **kw)
    cls: type[APIStatusError]
    if status in (400, 413, 422):
        cls = InvalidRequestError
    elif status == 401:
        cls = AuthenticationError
    elif status == 403:
        cls = PermissionDeniedError
    elif status == 404:
        cls = NotFoundError
    elif status == 409:
        cls = ConflictError
    elif status >= 500:
        cls = ServerError
    else:
        cls = APIStatusError
    return cls(message, **kw)
