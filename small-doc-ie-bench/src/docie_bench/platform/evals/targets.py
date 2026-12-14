"""What a suite evaluates: in-process analyzers, a running platform over HTTP, or callables."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from docie_bench.platform.evals.datasets import Span
from docie_bench.platform.evals.scorers import canonical_type

GUARD_CHECKS = ["prompt_injection", "jailbreak"]
RATE_LIMIT_RETRIES = 30


class TargetUnavailableError(Exception):
    """The target cannot run this suite (the suite is reported as skipped)."""


class EvalTargetError(Exception):
    """The target failed mid-run (HTTP error, bad payload): the run aborts."""


def _spans(raw: list[dict[str, Any]]) -> list[Span]:
    return [
        Span(canonical_type(str(s["type"])), int(s["start"]), int(s["end"]),
             str(s.get("text", s.get("value", ""))))
        for s in raw
    ]


def _mask(text: str, spans: list[Span]) -> str:
    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        text = f"{text[: span.start]}[{span.type}]{text[span.end :]}"
    return text


class InProcessTarget:
    """Offline baseline: the regex PII analyzer, guardrail heuristics, liteparse.

    PII uses the platform detection service when this build has it (regex +
    French business identifiers), else ``agents.pii``.
    """

    name = "inprocess"

    def __init__(self, *, parse_strategy: str = "liteparse") -> None:
        self.parse_strategy = parse_strategy
        try:
            self._detection: Any = importlib.import_module(
                "docie_bench.platform.security.detection"
            )
        except ImportError:
            self._detection = None

    @property
    def pii_analyzer(self) -> str:
        if self._detection is not None:
            return "platform.security.detection.detect_regex"
        return "agents.pii.analyze"

    @property
    def pii_types(self) -> frozenset[str]:
        if self._detection is not None:
            return frozenset(canonical_type(t) for t in self._detection.REGEX_TYPES)
        from docie_bench.agents import pii

        return frozenset(pii.PII_TYPES)

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "pii_analyzer": self.pii_analyzer,
            "anonymizer": "placeholder masking over the PII analyzer spans",
            "guardrails": "platform.security.guardrails heuristics",
            "parse_strategy": self.parse_strategy,
        }

    def detect_pii(self, text: str) -> list[Span]:
        if self._detection is not None:
            found = self._detection.detect_regex(text)
            return [Span(canonical_type(s.type), s.start, s.end, s.text) for s in found]
        from docie_bench.agents import pii

        return [Span(e.type, e.start, e.end, e.value) for e in pii.analyze(text)]

    def anonymize(self, text: str) -> str:
        return _mask(text, self.detect_pii(text))

    def check_prompt(self, text: str) -> str:
        try:
            guardrails: Any = importlib.import_module("docie_bench.platform.security.guardrails")
        except ImportError as exc:
            raise TargetUnavailableError(
                "in-process guardrail heuristics are not in this build "
                "(docie_bench.platform.security.guardrails)"
            ) from exc
        results = guardrails.heuristic_checks(text, GUARD_CHECKS)
        return str(guardrails.apply_thresholds(results, None))

    def parse(self, path: Path) -> str:
        from docie_bench.ocr.factory import get_ocr_backend

        blocks = get_ocr_backend(self.parse_strategy).extract(path)
        return "\n".join(block.text for block in blocks)


class HttpTarget:
    """A running platform, through its public ``/v1`` API (``X-API-Key`` auth)."""

    name = "http"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
        parse_strategy: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._sleep = sleep
        self.model = model
        self.parse_strategy = parse_strategy
        headers = {"X-API-Key": api_key} if api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=transport
        )
        self._pii_types: frozenset[str] | None = None
        self._pii_types_loaded = False

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "parse_strategy": self.parse_strategy,
        }

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """One call; a 429 waits out ``Retry-After`` (tenant rate limit) and retries."""
        for _ in range(RATE_LIMIT_RETRIES + 1):
            try:
                response = self._client.request(method, path, **kwargs)
            except httpx.HTTPError as exc:
                raise EvalTargetError(f"{method} {path}: {exc}") from exc
            if response.status_code != 429:
                break
            try:
                wait = float(response.headers.get("retry-after", "5"))
            except ValueError:
                wait = 5.0
            self._sleep(min(max(wait, 0.0), 120.0))
        if response.status_code == 404:
            raise TargetUnavailableError(f"{method} {path} is not served by {self.base_url}")
        if response.status_code >= 400:
            raise EvalTargetError(
                f"{method} {path} returned {response.status_code}: {response.text[:300]}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise EvalTargetError(f"{method} {path} returned non-JSON") from exc

    @property
    def pii_types(self) -> frozenset[str] | None:
        if not self._pii_types_loaded:
            self._pii_types_loaded = True
            try:
                body = self._request("GET", "/v1/security/pii/entities")
                wanted = {"regex", "model"} if self.model else {"regex"}
                self._pii_types = frozenset(
                    canonical_type(t["type"])
                    for analyzer in body.get("analyzers", [])
                    if analyzer.get("id") in wanted
                    for t in analyzer.get("types", [])
                )
            except (TargetUnavailableError, EvalTargetError, AttributeError, KeyError, TypeError):
                self._pii_types = None
        return self._pii_types

    def detect_pii(self, text: str) -> list[Span]:
        payload: dict[str, Any] = {"text": text}
        if self.model:
            payload |= {"analyzers": ["regex", "model"], "model": self.model}
        body = self._request("POST", "/v1/security/pii/detect", json=payload)
        try:
            return _spans(body["results"][0]["spans"])
        except (LookupError, TypeError, ValueError) as exc:
            raise EvalTargetError("pii/detect response has no results[0].spans") from exc

    def anonymize(self, text: str) -> str:
        body = self._request("POST", "/v1/security/anonymize", json={"text": text})
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            raise EvalTargetError("anonymize response has no 'text'")
        return str(body["text"])

    def check_prompt(self, text: str) -> str:
        payload: dict[str, Any] = {"text": text, "checks": GUARD_CHECKS}
        if self.model:
            payload["model"] = self.model
        body = self._request("POST", "/v1/security/guardrails/check", json=payload)
        if not isinstance(body, dict) or body.get("verdict") not in {"allow", "flag", "block"}:
            raise EvalTargetError("guardrails/check response has no valid 'verdict'")
        return str(body["verdict"])

    def parse(self, path: Path) -> str:
        data: dict[str, str] = {"formats": "text"}
        if self.parse_strategy:
            data["strategy"] = self.parse_strategy
        body = self._request(
            "POST",
            "/v1/documents/parse",
            files={"file": (path.name, path.read_bytes(), "application/pdf")},
            data=data,
        )
        if not isinstance(body, dict):
            raise EvalTargetError("parse response is not an object")
        if isinstance(body.get("text"), str):
            return str(body["text"])
        pages = body.get("pages")
        if not isinstance(pages, list) or not all(
            isinstance(p, dict) and isinstance(p.get("text"), str) for p in pages
        ):
            raise EvalTargetError("parse response has neither 'text' nor pages[].text")
        return "\n".join(p["text"] for p in pages)


@dataclass
class CallableTarget:
    """Plain callables, for custom analyzers and tests; a missing one skips its suite."""

    detect: Callable[[str], list[Span]] | None = None
    anonymizer: Callable[[str], str] | None = None
    guard: Callable[[str], str] | None = None
    parser: Callable[[Path], str] | None = None
    pii_types: frozenset[str] | None = None
    label: str = "callable"
    extra: dict[str, Any] = field(default_factory=dict)

    name = "callable"

    def describe(self) -> dict[str, Any]:
        return {"kind": self.name, "label": self.label, **self.extra}

    @staticmethod
    def _need(fn: Callable[..., Any] | None, what: str) -> Callable[..., Any]:
        if fn is None:
            raise TargetUnavailableError(f"no {what} callable given")
        return fn

    def detect_pii(self, text: str) -> list[Span]:
        return list(self._need(self.detect, "PII detector")(text))

    def anonymize(self, text: str) -> str:
        if self.anonymizer is None and self.detect is not None:
            return _mask(text, self.detect_pii(text))
        return str(self._need(self.anonymizer, "anonymizer")(text))

    def check_prompt(self, text: str) -> str:
        return str(self._need(self.guard, "guardrail")(text))

    def parse(self, path: Path) -> str:
        return str(self._need(self.parser, "parser")(path))
