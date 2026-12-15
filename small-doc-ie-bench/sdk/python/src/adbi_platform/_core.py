"""Transport-independent pieces: call specs, file inputs, SSE decoding, retry policy."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Generic, TypeVar, Union

import httpx

from ._errors import AdbiError, StreamError

T = TypeVar("T")

FileInput = Union[str, "os.PathLike[str]", bytes, IO[bytes]]

RETRYABLE_STATUSES = frozenset({502, 503, 504})
DEFAULT_TIMEOUT = httpx.Timeout(120.0, connect=10.0)
DEFAULT_FILENAME = "document.pdf"


@dataclass
class Call(Generic[T]):
    """One HTTP call and how to turn its JSON body into ``T``.

    ``retry`` marks calls that are safe to repeat (reads and side-effect-free
    compute); only those are retried on 502/503/504 or a failed connection.
    """

    method: str
    path: str
    parse: Callable[[Any], T]
    json: Any = None
    params: dict[str, Any] | None = None
    files: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    retry: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)

    def request_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self.json is not None:
            kw["json"] = self.json
        if self.params:
            kw["params"] = {k: v for k, v in self.params.items() if v is not None}
        if self.files is not None:
            kw["files"] = self.files
        if self.data is not None:
            kw["data"] = {k: v for k, v in self.data.items() if v is not None}
        if self.extra_headers:
            kw["headers"] = self.extra_headers
        return kw


def compact(**values: Any) -> dict[str, Any]:
    """Drop ``None`` values so the server applies its own defaults."""
    return {k: v for k, v in values.items() if v is not None}


def read_file(file: FileInput, filename: str | None = None) -> tuple[bytes, str]:
    if isinstance(file, bytes):
        return file, filename or DEFAULT_FILENAME
    if isinstance(file, str | os.PathLike):
        path = Path(file)
        return path.read_bytes(), filename or path.name
    content = file.read()
    name = filename or Path(str(getattr(file, "name", "") or DEFAULT_FILENAME)).name
    return content, name


def file_b64(file: FileInput, filename: str | None = None) -> dict[str, str]:
    content, name = read_file(file, filename)
    return {"content_b64": base64.b64encode(content).decode("ascii"), "filename": name}


def multipart_file(file: FileInput, filename: str | None = None) -> dict[str, Any]:
    content, name = read_file(file, filename)
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return {"file": (name, content, mime)}


def backoff_delay(attempt: int, base: float, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return min(retry_after, 60.0)
    if base <= 0:
        return 0.0
    return min(base * 2.0**attempt, 30.0) * (0.5 + random.random() / 2)  # noqa: S311


def items(body: Any, *keys: str) -> list[Any]:
    """A list body, or the first list found under one of ``keys``."""
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for key in (*keys, "items", "data"):
            value = body.get(key)
            if isinstance(value, list):
                return value
    return []


_DONE = object()


class SSEDecoder:
    """Turns SSE lines into JSON payloads; ignores comments, stops at ``[DONE]``."""

    def __init__(self) -> None:
        self._data: list[str] = []
        self.done = False

    def feed(self, line: str) -> Any:
        """Feed one line (without newline); returns a decoded event, ``None``, or ``_DONE``."""
        line = line.rstrip("\r")
        if line == "":
            return self._flush()
        if line.startswith(":"):
            return None
        name, _, value = line.partition(":")
        if name == "data":
            self._data.append(value[1:] if value.startswith(" ") else value)
        return None

    def close(self) -> Any:
        return self._flush()

    def _flush(self) -> Any:
        if not self._data:
            return None
        raw = "\n".join(self._data)
        self._data = []
        if raw.strip() == "[DONE]":
            self.done = True
            return _DONE
        try:
            event = json.loads(raw)
        except ValueError as exc:
            raise AdbiError(f"malformed stream event: {raw[:200]!r}") from exc
        raise_stream_error(event)
        return event


def raise_stream_error(event: Any) -> None:
    if isinstance(event, dict) and (event.get("type") == "error" or "error" in event):
        error = event.get("error")
        if isinstance(error, dict):
            raise StreamError(
                str(error.get("message") or "stream failed"),
                error_type=error.get("type"),
                code=None if error.get("code") is None else str(error.get("code")),
            )
        if error is not None or event.get("type") == "error":
            raise StreamError(str(error or "stream failed"))


def is_done(value: Any) -> bool:
    return value is _DONE
