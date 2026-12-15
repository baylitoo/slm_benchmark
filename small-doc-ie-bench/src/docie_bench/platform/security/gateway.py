"""Privacy gateway core: mask an OpenAI chat request, forward it to a frontier
provider, restore placeholders in the answer (buffered or streamed).

Masking reuses the ``proxy_security`` placeholder mechanics (``agents.pii``):
one stable ``[TYPE_n]`` per value across the whole request, restored by plain
substitution. Raw values never leave the process and are never reported.

Timing (``adbi_gateway.timing_ms``), all from one monotonic clock:

- ``upstream``: time spent waiting on the provider only: sending the request
  until its first byte (``upstream_ttfb``), then every wait for more of the
  answer.
- ``downstream`` (streams): time the gateway was suspended while the caller
  took a frame. A slow reader shows here, not in ``upstream`` or ``overhead``.
- ``overhead``: what the gateway added, ``total - upstream - downstream``. Of
  it ``mask``, ``guardrails``, ``policy`` and ``restore`` are timed directly
  and ``other`` is the rest: egress check, upstream lookup, wire translation,
  SSE parsing and serialization.
- ``total``: wall time of the request (a stream: until its last frame is built).
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, Field

from docie_bench.agents import pii
from docie_bench.platform.security.gateway_egress import Destination, PinnedTransport

ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_DEFAULT_MAX_TOKENS = 4096
UPSTREAM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
REDACTED = "***"

_transport_override: httpx.AsyncBaseTransport | None = None


def configure_http_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Test seam: route every upstream call through ``transport``."""
    global _transport_override
    _transport_override = transport


_clock: Callable[[], float] = time.perf_counter


def configure_clock(clock: Callable[[], float] | None) -> None:
    """Test seam: the monotonic clock every gateway duration is read from."""
    global _clock
    _clock = clock or time.perf_counter


def now() -> float:
    return _clock()


CHARS_PER_TOKEN = 4


@dataclass
class Timing:
    """Seconds spent per gateway phase for one request. Durations only."""

    started: float = field(default_factory=now)
    mask: float = 0.0
    guardrails: float = 0.0
    policy: float = 0.0
    restore: float = 0.0
    upstream: float = 0.0
    upstream_ttfb: float | None = None
    downstream: float | None = None
    total: float | None = None
    input_chars: int = 0

    def elapsed(self) -> float:
        return now() - self.started

    def finish(self) -> None:
        self.total = self.elapsed()

    def overhead(self) -> float:
        """Everything the gateway adds: wall time minus the waits on the
        provider and on the caller reading a stream."""
        total = self.total if self.total is not None else self.elapsed()
        return max(total - self.upstream - (self.downstream or 0.0), 0.0)

    def as_ms(self) -> dict[str, Any]:
        def ms(seconds: float) -> float:
            return round(seconds * 1000, 3)

        total = self.total if self.total is not None else self.elapsed()
        named = self.mask + self.guardrails + self.policy + self.restore
        out: dict[str, Any] = {
            "mask": ms(self.mask),
            "guardrails": ms(self.guardrails),
            "policy": ms(self.policy),
            "restore": ms(self.restore),
            # Egress check, upstream lookup, wire translation.
            "other": ms(max(self.overhead() - named, 0.0)),
            "overhead": ms(self.overhead()),
            "upstream": ms(self.upstream),
            "total": ms(total),
            "input_chars": self.input_chars,
            "input_tokens_estimate": self.input_chars // CHARS_PER_TOKEN,
        }
        if self.upstream_ttfb is not None:
            out["upstream_ttfb"] = ms(self.upstream_ttfb)
        if self.downstream is not None:
            out["downstream"] = ms(self.downstream)
        return out

    def headers(self) -> dict[str, str]:
        """``x-adbi-gateway-overhead-ms`` and ``server-timing`` for SDK clients."""
        values = self.as_ms()
        names = ("mask", "guardrails", "policy", "restore", "upstream", "overhead")
        entries = [f"{name};dur={values[name]}" for name in names]
        if "upstream_ttfb" in values:
            entries.append(f"upstream-ttfb;dur={values['upstream_ttfb']}")
        return {
            "x-adbi-gateway-overhead-ms": str(values["overhead"]),
            "server-timing": ", ".join(entries),
        }


def http_client(destination: Destination | None = None) -> httpx.AsyncClient:
    """Client for one forward; with ``destination`` every connection is pinned
    to its validated address."""
    transport: httpx.AsyncBaseTransport = _transport_override or httpx.AsyncHTTPTransport()
    if destination is not None:
        transport = PinnedTransport(transport, destination)
    return httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT, transport=transport, follow_redirects=False)


class GatewayError(Exception):
    """An OpenAI-shaped error answer (``{"error": {...}}``)."""

    def __init__(self, message: str, *, status_code: int, error_type: str) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type

    def body(self) -> dict[str, Any]:
        error = {"message": self.message, "type": self.error_type, "code": self.error_type}
        return {"error": error}


class GuardrailOptions(BaseModel):
    checks: list[str] = Field(default_factory=lambda: ["prompt_injection", "jailbreak", "secrets"])
    thresholds: dict[str, dict[str, float]] | None = None
    denylist: list[str] = Field(default_factory=list)
    model: str | None = Field(
        default=None,
        description="Classifier deployment scoring the checks on top of the heuristics.",
    )


class GatewayOptions(BaseModel):
    """The request body's ``adbi`` field."""

    entity_types: list[str] | None = None
    analyzers: list[str] = Field(default_factory=lambda: ["regex"])
    guard_model: str | None = None
    guardrails: GuardrailOptions | None = None
    restore: bool = True


@dataclass(frozen=True)
class Upstream:
    """A resolved upstream, API key decrypted (in-process only)."""

    name: str
    kind: str
    base_url: str
    api_key: str | None
    default_model: str | None = None
    allowed_models: tuple[str, ...] = ()
    drop_unsupported_params: bool = False


@dataclass
class MaskResult:
    messages: list[dict[str, Any]]
    placeholders: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    # Entity type -> irreversible operator (mask, redact, hash) a policy sets;
    # those values are rewritten for good, every other type gets a placeholder.
    operators: dict[str, str] = field(default_factory=dict)
    operator_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class OutboundRequest:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]

    def redacted_headers(self) -> dict[str, str]:
        secret = {"authorization", "x-api-key"}
        return {k: (REDACTED if k.lower() in secret else v) for k, v in self.headers.items()}


# ---------------------------------------------------------------------------
# Detection (the shared platform.security.detection service; agents.pii without it)
# ---------------------------------------------------------------------------

AnalyzeFn = Callable[[str], Awaitable[list[pii.PiiEntity]]]


def _optional(module: str) -> Any | None:
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def build_analyzer(options: GatewayOptions) -> AnalyzeFn:
    detection = _optional("docie_bench.platform.security.detection")
    entity_types = options.entity_types

    if detection is None:
        if "model" in options.analyzers:
            raise GatewayError(
                "the model PII analyzer is not available on this server",
                status_code=400,
                error_type="analyzer_unavailable",
            )

        async def regex_only(text: str) -> list[pii.PiiEntity]:
            return pii.analyze(text, entity_types)

        return regex_only

    async def detect(text: str) -> list[pii.PiiEntity]:
        try:
            spans = await detection.detect_async(
                text,
                entity_types=entity_types,
                analyzers=tuple(options.analyzers),
                guard_model=options.guard_model,
            )
        except detection.DetectionError as exc:
            raise GatewayError(
                f"PII detection failed: {exc.message}",
                status_code=502,
                error_type="pii_detection_failed",
            ) from exc
        return [pii.PiiEntity(s.type, s.text, s.start, s.end) for s in spans]

    return detect


# ---------------------------------------------------------------------------
# Masking / restoring
# ---------------------------------------------------------------------------


async def _mask_text(text: str, analyze: AnalyzeFn, result: MaskResult) -> str:
    found = await analyze(text)
    for entity in found:
        result.counts[entity.type] = result.counts.get(entity.type, 0) + 1
    if not result.operators:
        for _ in found:
            _count_operator(result, "placeholder")
        masked, _ = pii.anonymize(text, found, placeholders=result.placeholders)
        return masked
    from docie_bench.platform.security.policy_engine import operator_replacement

    # Irreversible operators rewrite in place; the rest keep their value at a
    # shifted offset and get a placeholder below.
    pieces: list[str] = []
    kept: list[pii.PiiEntity] = []
    cursor = length = 0
    for entity in sorted(found, key=lambda e: e.start):
        if entity.start < cursor:
            continue
        prefix = text[cursor : entity.start]
        operator = result.operators.get(entity.type)
        if operator:
            replacement = operator_replacement(operator, entity)
        else:
            replacement = entity.value
            start = length + len(prefix)
            kept.append(pii.PiiEntity(entity.type, entity.value, start, start + len(replacement)))
        _count_operator(result, operator or "placeholder")
        pieces += [prefix, replacement]
        length += len(prefix) + len(replacement)
        cursor = entity.end
    pieces.append(text[cursor:])
    masked, _ = pii.anonymize("".join(pieces), kept, placeholders=result.placeholders)
    return masked


def _count_operator(result: MaskResult, operator: str) -> None:
    result.operator_counts[operator] = result.operator_counts.get(operator, 0) + 1


async def mask_messages(
    messages: Sequence[dict[str, Any]],
    analyze: AnalyzeFn,
    operators: dict[str, str] | None = None,
) -> MaskResult:
    """Mask every message's text, assistant turns included: a client replays
    restored answers, so prior assistant text carries raw values too."""
    result = MaskResult(messages=[], operators=dict(operators or {}))
    for message in messages:
        out = dict(message)
        content = message.get("content")
        if isinstance(content, str):
            out["content"] = await _mask_text(content, analyze, result)
        elif isinstance(content, list):
            parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    masked = await _mask_text(str(part.get("text", "")), analyze, result)
                    parts.append({**part, "text": masked})
                else:
                    parts.append(part)
            out["content"] = parts
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            masked_calls = []
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    args = await _mask_text(fn["arguments"], analyze, result)
                    call = {**call, "function": {**fn, "arguments": args}}
                masked_calls.append(call)
            out["tool_calls"] = masked_calls
        result.messages.append(out)
    return result


async def _mask_schema(schema: Any, analyze: AnalyzeFn, result: MaskResult) -> Any:
    """Mask every ``description`` string inside a JSON schema."""
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for key, value in schema.items():
            if key == "description" and isinstance(value, str):
                out[key] = await _mask_text(value, analyze, result)
            else:
                out[key] = await _mask_schema(value, analyze, result)
        return out
    if isinstance(schema, list):
        return [await _mask_schema(item, analyze, result) for item in schema]
    return schema


async def _mask_strings(value: Any, analyze: AnalyzeFn, result: MaskResult) -> Any:
    if isinstance(value, str):
        return await _mask_text(value, analyze, result)
    if isinstance(value, dict):
        return {k: await _mask_strings(v, analyze, result) for k, v in value.items()}
    if isinstance(value, list):
        return [await _mask_strings(v, analyze, result) for v in value]
    return value


async def _mask_url(url: str, analyze: AnalyzeFn, result: MaskResult) -> str:
    """Drop query parameters whose value looks like personal data (the value
    cannot be replaced by a placeholder without breaking the URL anyway)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.query:
        return url
    kept: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        found = await analyze(value)
        if found:
            for entity in found:
                result.counts[entity.type] = result.counts.get(entity.type, 0) + 1
        else:
            kept.append((key, value))
    return urlunsplit(parts._replace(query=urlencode(kept)))


async def mask_request(
    body: dict[str, Any], analyze: AnalyzeFn, operators: dict[str, str] | None = None
) -> MaskResult:
    """Mask every textual field that leaves the platform: message text, tool
    call arguments, image URL query values, ``user``, ``metadata`` string
    values, and tool/parameter descriptions. Image bytes are not inspected.

    ``operators`` maps an entity type to an irreversible operator (mask,
    redact, hash): those values are rewritten and never restored."""
    result = await mask_messages(body.get("messages") or [], analyze, operators)
    for message in result.messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if isinstance(url, str):
                masked = await _mask_url(url, analyze, result)
                new_image = {**image, "url": masked} if isinstance(image, dict) else masked
                content[index] = {**part, "image_url": new_image}
    if isinstance(body.get("user"), str):
        result.extras["user"] = await _mask_text(body["user"], analyze, result)
    if isinstance(body.get("metadata"), dict):
        result.extras["metadata"] = await _mask_strings(body["metadata"], analyze, result)
    if isinstance(body.get("tools"), list):
        result.extras["tools"] = [await _mask_schema(t, analyze, result) for t in body["tools"]]
    return result


# Sampling parameters a provider model family rejects. Only consulted when the
# upstream has drop_unsupported_params; anything not listed is forwarded as is.
UNSUPPORTED_PARAMS: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "anthropic": [
        (
            (
                "claude-opus-4-7*",
                "claude-opus-4-8*",
                "claude-opus-5*",
                "claude-sonnet-5*",
                "claude-haiku-5*",
                "claude-fable-*",
                "claude-mythos-*",
            ),
            ("temperature", "top_p", "top_k"),
        )
    ],
}


def drop_unsupported(upstream: Upstream, model: str, body: dict[str, Any]) -> list[str]:
    """Remove sampling params ``model`` rejects; returns the dropped names."""
    if not upstream.drop_unsupported_params:
        return []
    dropped: list[str] = []
    for patterns, params in UNSUPPORTED_PARAMS.get(upstream.kind, []):
        if any(fnmatchcase(model, p) for p in patterns):
            for param in params:
                if body.pop(param, None) is not None:
                    dropped.append(param)
    return sorted(set(dropped))


def restore_completion(completion: dict[str, Any], placeholders: dict[str, str]) -> None:
    for choice in completion.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            continue
        if isinstance(message.get("content"), str):
            message["content"] = pii.deanonymize(message["content"], placeholders)
        for call in message.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fn["arguments"] = pii.deanonymize(fn["arguments"], placeholders)


class StreamRestorer:
    """Restores placeholders in a token stream where one placeholder may be
    split across chunks: a tail that could still grow into an issued
    placeholder is held back until the next chunk (or :meth:`flush`)."""

    def __init__(self, placeholders: dict[str, str]) -> None:
        self._placeholders = placeholders
        self._buffer = ""

    def _held_tail(self, text: str) -> int:
        start = text.rfind("[")
        if start == -1:
            return len(text)
        tail = text[start:]
        if "]" not in tail and any(p.startswith(tail) for p in self._placeholders):
            return start
        return len(text)

    def feed(self, delta: str) -> str:
        if not self._placeholders:
            return delta
        text = pii.deanonymize(self._buffer + delta, self._placeholders)
        cut = self._held_tail(text)
        self._buffer = text[cut:]
        return text[:cut]

    def flush(self) -> str:
        out, self._buffer = pii.deanonymize(self._buffer, self._placeholders), ""
        return out


# ---------------------------------------------------------------------------
# Guardrails / policy / audit (sibling modules, optional until merged)
# ---------------------------------------------------------------------------


def guardrails_available() -> bool:
    return _optional("docie_bench.platform.security.guardrails") is not None


def _heuristic_results(text: str, options: GuardrailOptions) -> tuple[Any, dict[str, Any]]:
    guardrails = _optional("docie_bench.platform.security.guardrails")
    if guardrails is None:
        raise GatewayError(
            "guardrails were requested but the guardrails module is not installed",
            status_code=503,
            error_type="guardrails_unavailable",
        )
    unknown = sorted(set(options.checks) - set(guardrails.CHECK_IDS))
    if unknown:
        raise GatewayError(
            f"unknown guardrail checks: {', '.join(unknown)}",
            status_code=400,
            error_type="invalid_request",
        )
    results = guardrails.heuristic_checks(text, list(options.checks), denylist=options.denylist)
    return guardrails, results


def _guardrail_view(guardrails: Any, results: dict[str, Any], options: GuardrailOptions) -> Any:
    verdict = guardrails.apply_thresholds(results, options.thresholds)
    flagged = sorted(check for check, r in results.items() if r.verdict != "allow")
    return {"verdict": verdict, "flagged": flagged}


def run_guardrails(text: str, options: GuardrailOptions) -> dict[str, Any]:
    """The heuristic layer alone."""
    guardrails, results = _heuristic_results(text, options)
    view: dict[str, Any] = _guardrail_view(guardrails, results, options)
    return view


def guard_http_client() -> httpx.AsyncClient:
    """Client for the classifier deployment (a seam so tests can mock it)."""
    return httpx.AsyncClient()


def _resolve_guard(selector: str) -> Any:
    from docie_bench.serving.profile_resolver import resolve_extraction_profile

    return resolve_extraction_profile(model_profile=selector)


async def check_guardrails(text: str, options: GuardrailOptions) -> dict[str, Any]:
    """Heuristics, raised by ``options.model`` (a classifier deployment) when set.

    A classifier that cannot answer does not fail the request: the heuristic
    verdict stands and ``model.error`` says why.
    """
    if not options.model:
        return run_guardrails(text, options)
    from docie_bench.platform import deployments

    guardrails, results = _heuristic_results(text, options)
    model: dict[str, Any] = {"name": options.model, "used": False, "error": None}
    try:
        profile = _resolve_guard(options.model)
        async with guard_http_client() as client:
            signals = await guardrails.classify_with_model(
                text,
                profile=profile,
                http_client=client,
                checks=list(options.checks),
                kind=deployments.classifier_kind_for(options.model, model=profile.model),
            )
    except Exception as exc:  # noqa: BLE001 - resolver and guard raise unrelated types
        model["error"] = str(exc)
    else:
        guardrails.merge_model(results, signals)
        model["used"] = True
    view: dict[str, Any] = _guardrail_view(guardrails, results, options)
    view["model"] = model
    return view


def policy_operators(spec: Any) -> dict[str, str]:
    """Entity type -> irreversible operator of a policy in PII ``anonymize``
    mode. ``replace`` (the default) stays a restorable placeholder."""
    if spec.pii.mode != "anonymize":
        return {}
    return {
        kind: operator
        for kind, operator in spec.pii.operators.items()
        if operator in ("mask", "redact", "hash")
    }


@dataclass(frozen=True)
class PolicyOutcome:
    """The policy that governed a request and what it decided."""

    decision: Any
    spec: Any

    def view(self) -> dict[str, Any]:
        """Names and flags for the response extension; findings carry no input."""
        return {
            "name": self.decision.policy,
            "action": self.decision.action,
            "matched_by": self.decision.matched_by,
            "findings": [f.name for f in self.decision.findings],
            "retain_payloads": self.decision.retain_payloads,
        }


async def enforce_policy(tenant: Any, text: str, model: str) -> PolicyOutcome | None:
    """Apply the caller's security policy when that module is present; raises
    its HTTPException on a block. None when no policy governs the caller."""
    enforcement = _optional("docie_bench.platform.security.policy_enforcement")
    if enforcement is None:
        return None
    enforcer = enforcement.enforce_policy("gateway")(tenant)
    decision = await enforcer.check(text, model=model)
    if enforcer.policy is None:
        return None
    return PolicyOutcome(decision=decision, spec=enforcer.policy.spec)


def apply_policy_masking(options: GatewayOptions, spec: Any) -> GatewayOptions:
    """A policy in PII ``anonymize`` mode masks its types whatever the request
    asked: the caller's ``adbi`` options cannot narrow it. The policy's guard
    model is the ``model`` analyzer, whatever ``adbi.guard_model`` names.

    Its irreversible per-type operators come from :func:`policy_operators`.
    """
    if spec.pii.mode != "anonymize":
        return options
    entity_types = options.entity_types
    if entity_types is not None:
        entity_types = (
            sorted({*entity_types, *spec.pii.entities}) if spec.pii.entities else None
        )
    analyzers = options.analyzers if "regex" in options.analyzers else ["regex", *options.analyzers]
    guard_model = spec.guard_model or options.guard_model
    if guard_model and "model" not in analyzers:
        analyzers = [*analyzers, "model"]
    return options.model_copy(
        update={"entity_types": entity_types, "analyzers": analyzers, "guard_model": guard_model}
    )


def audit(**fields: Any) -> None:
    store = _optional("docie_bench.platform.security.audit_store")
    if store is not None:
        known = inspect.signature(store.record_event).parameters
        if "overhead_ms" not in known:
            fields.pop("overhead_ms", None)
        store.record_event(action="gateway.chat", **fields)


# ---------------------------------------------------------------------------
# Provider wire formats
# ---------------------------------------------------------------------------


def choose_model(upstream: Upstream, requested: str | None) -> str:
    model = (requested or "").strip() or upstream.default_model
    if not model:
        raise GatewayError(
            f"no model given and upstream {upstream.name!r} has no default model",
            status_code=400,
            error_type="invalid_request",
        )
    if upstream.allowed_models and not any(fnmatchcase(model, p) for p in upstream.allowed_models):
        raise GatewayError(
            f"model {model!r} is not allowed on upstream {upstream.name!r}",
            status_code=403,
            error_type="model_not_allowed",
        )
    return model


def _openai_request(upstream: Upstream, body: dict[str, Any]) -> OutboundRequest:
    headers = {"Content-Type": "application/json"}
    if upstream.api_key:
        headers["Authorization"] = f"Bearer {upstream.api_key}"
    return OutboundRequest(f"{upstream.base_url.rstrip('/')}/chat/completions", headers, body)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


_DATA_URL = re.compile(r"^data:(?P<media>[\w/+.-]+);base64,(?P<data>.+)$", re.DOTALL)


def _anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            blocks.append({"type": "text", "text": str(part.get("text", ""))})
        elif part.get("type") == "image_url":
            url = part.get("image_url", {})
            url = url.get("url", "") if isinstance(url, dict) else str(url)
            match = _DATA_URL.match(url)
            source = (
                {"type": "base64", "media_type": match["media"], "data": match["data"]}
                if match
                else {"type": "url", "url": url}
            )
            blocks.append({"type": "image", "source": source})
        else:
            raise GatewayError(
                f"content part {part.get('type')!r} cannot be sent to an Anthropic upstream",
                status_code=400,
                error_type="unsupported_content",
            )
    return blocks


def _append(messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    if not blocks:
        return
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": blocks})


def _tool_choice(choice: Any) -> dict[str, Any] | None:
    if choice in (None, "auto"):
        return {"type": "auto"} if choice else None
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    if isinstance(choice, dict) and isinstance(choice.get("function"), dict):
        return {"type": "tool", "name": choice["function"].get("name")}
    raise GatewayError(
        f"unsupported tool_choice {choice!r}", status_code=400, error_type="invalid_request"
    )


def to_anthropic(body: dict[str, Any]) -> dict[str, Any]:
    """OpenAI chat request -> Anthropic Messages request."""
    system: list[str] = []
    messages: list[dict[str, Any]] = []
    for message in body.get("messages") or []:
        role = message.get("role")
        if role in ("system", "developer"):
            system.append(_text_of(message.get("content")))
        elif role == "user":
            _append(messages, "user", _anthropic_blocks(message.get("content")))
        elif role == "assistant":
            blocks = _anthropic_blocks(message.get("content") or "")
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id"),
                        "name": fn.get("name"),
                        "input": arguments,
                    }
                )
            _append(messages, "assistant", blocks)
        elif role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id"),
                "content": _text_of(message.get("content")),
            }
            _append(messages, "user", [result])
        else:
            raise GatewayError(
                f"unsupported message role {role!r}",
                status_code=400,
                error_type="invalid_request",
            )

    out: dict[str, Any] = {
        "model": body["model"],
        "messages": messages,
        "max_tokens": body.get("max_tokens")
        or body.get("max_completion_tokens")
        or ANTHROPIC_DEFAULT_MAX_TOKENS,
    }
    if system:
        out["system"] = "\n\n".join(s for s in system if s)
    for key in ("temperature", "top_p", "top_k"):
        if body.get(key) is not None:
            out[key] = body[key]
    stop = body.get("stop")
    if stop:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    if body.get("stream"):
        out["stream"] = True
    tools = body.get("tools")
    if tools:
        out["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters")
                or {"type": "object", "properties": {}},
            }
            for t in tools
            if isinstance(t, dict) and t.get("type") == "function"
        ]
    choice = _tool_choice(body.get("tool_choice"))
    if choice is not None:
        out["tool_choice"] = choice
    return out


_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def from_anthropic(message: dict[str, Any]) -> dict[str, Any]:
    """Anthropic Messages response -> OpenAI chat completion."""
    text: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in message.get("content") or []:
        if block.get("type") == "text":
            text.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            calls.append(
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
    answer: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text) if text or not calls else None,
    }
    if calls:
        answer["tool_calls"] = calls
    usage = message.get("usage") or {}
    prompt, completion = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    return {
        "id": message.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message.get("model"),
        "choices": [
            {
                "index": 0,
                "message": answer,
                "finish_reason": _STOP_REASONS.get(str(message.get("stop_reason")), "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def _anthropic_request(upstream: Upstream, body: dict[str, Any]) -> OutboundRequest:
    headers = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
    if upstream.api_key:
        headers["x-api-key"] = upstream.api_key
    return OutboundRequest(f"{upstream.base_url.rstrip('/')}/messages", headers, to_anthropic(body))


def build_outbound(upstream: Upstream, body: dict[str, Any]) -> OutboundRequest:
    if upstream.kind == "anthropic":
        return _anthropic_request(upstream, body)
    return _openai_request(upstream, body)


# ---------------------------------------------------------------------------
# Forwarding
# ---------------------------------------------------------------------------


_SAMPLING_PARAM = re.compile(r"\b(temperature|top_p|top_k)\b")


def _upstream_error(response: httpx.Response, upstream: Upstream) -> GatewayError:
    try:
        payload = response.json()
        error = payload.get("error") if isinstance(payload, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
    except ValueError:
        detail = None
    detail = detail or f"HTTP {response.status_code}"
    if 300 <= response.status_code < 400:
        return GatewayError(
            f"upstream {upstream.name!r} answered with a redirect; redirects are not followed",
            status_code=502,
            error_type="upstream_redirect",
        )
    if response.status_code == 400 and _SAMPLING_PARAM.search(detail):
        return GatewayError(
            f"upstream {upstream.name!r} rejected a sampling parameter: {detail}. "
            "Remove it from the request or enable drop_unsupported_params on the upstream.",
            status_code=400,
            error_type="unsupported_parameter",
        )
    if response.status_code in (401, 403):
        return GatewayError(
            f"upstream {upstream.name!r} rejected the stored credentials: {detail}",
            status_code=502,
            error_type="upstream_auth_failed",
        )
    status = response.status_code if 400 <= response.status_code < 500 else 502
    return GatewayError(
        f"upstream {upstream.name!r}: {detail}", status_code=status, error_type="upstream_error"
    )


def _network_error(exc: httpx.HTTPError, upstream: Upstream) -> GatewayError:
    if isinstance(exc, httpx.TimeoutException):
        return GatewayError(
            f"upstream {upstream.name!r} timed out", status_code=504, error_type="upstream_timeout"
        )
    return GatewayError(
        f"upstream {upstream.name!r} is unreachable ({type(exc).__name__})",
        status_code=502,
        error_type="upstream_unreachable",
    )


async def complete(
    upstream: Upstream,
    outbound: OutboundRequest,
    *,
    client: httpx.AsyncClient,
    timing: Timing | None = None,
) -> dict[str, Any]:
    request = client.build_request(
        "POST", outbound.url, json=outbound.body, headers=outbound.headers
    )
    sent = now()
    try:
        response = await client.send(request, stream=True)
        try:
            if timing is not None:
                timing.upstream_ttfb = now() - sent
            await response.aread()
        finally:
            await response.aclose()
    except httpx.HTTPError as exc:
        raise _network_error(exc, upstream) from exc
    finally:
        if timing is not None:
            timing.upstream = now() - sent
    if response.status_code >= 300:
        raise _upstream_error(response, upstream)
    try:
        payload = response.json()
    except ValueError as exc:
        raise GatewayError(
            f"upstream {upstream.name!r} returned a non-JSON answer",
            status_code=502,
            error_type="upstream_error",
        ) from exc
    if not isinstance(payload, dict):
        raise GatewayError(
            f"upstream {upstream.name!r} returned an unexpected answer",
            status_code=502,
            error_type="upstream_error",
        )
    return from_anthropic(payload) if upstream.kind == "anthropic" else payload


async def open_stream(
    upstream: Upstream,
    outbound: OutboundRequest,
    *,
    client: httpx.AsyncClient,
    timing: Timing | None = None,
) -> httpx.Response:
    """Send the streaming request and fail BEFORE any byte reaches the caller
    when the provider answers with an error status."""
    request = client.build_request(
        "POST", outbound.url, json=outbound.body, headers=outbound.headers
    )
    sent = now()
    try:
        response = await client.send(request, stream=True)
    except httpx.HTTPError as exc:
        raise _network_error(exc, upstream) from exc
    finally:
        if timing is not None:
            timing.upstream = timing.upstream_ttfb = now() - sent
    if response.status_code >= 300:
        await response.aread()
        await response.aclose()
        raise _upstream_error(response, upstream)
    return response


async def _sse_events(
    response: httpx.Response, timing: Timing | None = None
) -> AsyncIterator[str]:
    """``data:`` payloads of an SSE stream (multi-line data joined). Each wait
    for the provider's next line is added to ``timing.upstream``."""
    data: list[str] = []
    lines = response.aiter_lines()
    while True:
        begun = now()
        try:
            line = await anext(lines)
        except StopAsyncIteration:
            break
        finally:
            if timing is not None:
                timing.upstream += now() - begun
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield "\n".join(data)


async def _openai_chunks(
    response: httpx.Response, timing: Timing | None = None
) -> AsyncIterator[dict[str, Any]]:
    async for data in _sse_events(response, timing):
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


async def _anthropic_chunks(
    response: httpx.Response, model: str, timing: Timing | None = None
) -> AsyncIterator[dict[str, Any]]:
    """Anthropic stream events -> OpenAI ``chat.completion.chunk`` dicts."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    tool_index: dict[int, int] = {}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    async for data in _sse_events(response, timing):
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "message_start":
            yield chunk({"role": "assistant", "content": ""})
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use":
                index = tool_index.setdefault(int(event.get("index", 0)), len(tool_index))
                yield chunk(
                    {
                        "tool_calls": [
                            {
                                "index": index,
                                "id": block.get("id"),
                                "type": "function",
                                "function": {"name": block.get("name"), "arguments": ""},
                            }
                        ]
                    }
                )
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta":
                yield chunk({"content": delta.get("text", "")})
            elif delta.get("type") == "input_json_delta":
                index = tool_index.get(int(event.get("index", 0)), 0)
                yield chunk(
                    {
                        "tool_calls": [
                            {
                                "index": index,
                                "function": {"arguments": delta.get("partial_json", "")},
                            }
                        ]
                    }
                )
        elif kind == "message_delta":
            reason = (event.get("delta") or {}).get("stop_reason")
            if reason:
                yield chunk({}, _STOP_REASONS.get(reason, "stop"))
        elif kind == "error":
            error = event.get("error") or {}
            raise GatewayError(
                f"upstream stream error: {error.get('message', 'unknown')}",
                status_code=502,
                error_type="upstream_error",
            )
        elif kind == "message_stop":
            return


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


async def restored_stream(
    upstream: Upstream,
    response: httpx.Response,
    *,
    client: httpx.AsyncClient,
    model: str,
    placeholders: dict[str, str],
    extension: dict[str, Any],
    restore: bool = True,
    on_done: Callable[[str], None] | None = None,
    timing: Timing | None = None,
) -> AsyncIterator[bytes]:
    """Re-emit the provider stream as OpenAI SSE with placeholders restored.

    With ``timing`` the stream ends on one extra chunk (empty delta) whose
    ``adbi_gateway.timing_ms`` carries the final durations. Only the waits on
    the provider count as upstream; time suspended at a ``yield`` is the caller
    reading (downstream); the rest is gateway overhead."""
    active = placeholders if restore else {}
    restoring = 0.0
    downstream = 0.0
    sent = 0.0

    def restored(restorer: StreamRestorer, delta: str | None) -> str:
        nonlocal restoring
        begun = now()
        out = restorer.flush() if delta is None else restorer.feed(delta)
        restoring += now() - begun
        return out

    def settle() -> None:
        if timing is not None and timing.total is None:
            timing.restore = restoring
            timing.downstream = downstream
            timing.finish()
    content: dict[int, StreamRestorer] = {}
    arguments: dict[tuple[int, int], StreamRestorer] = {}
    outcome = "allow"
    first = True
    last_id: Any = None

    def flush_choice(index: int) -> tuple[str, list[dict[str, Any]]]:
        text = restored(content.pop(index), None) if index in content else ""
        calls: list[dict[str, Any]] = []
        for key in [k for k in arguments if k[0] == index]:
            rest = restored(arguments.pop(key), None)
            if rest:
                calls.append({"index": key[1], "function": {"arguments": rest}})
        return text, calls

    chunks = (
        _anthropic_chunks(response, model, timing)
        if upstream.kind == "anthropic"
        else _openai_chunks(response, timing)
    )
    try:
        async for chunk in chunks:
            for choice in chunk.get("choices") or []:
                index = int(choice.get("index", 0))
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    restorer = content.setdefault(index, StreamRestorer(active))
                    delta["content"] = restored(restorer, delta["content"])
                for call in delta.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    if isinstance(fn.get("arguments"), str):
                        key = (index, int(call.get("index", 0)))
                        restorer = arguments.setdefault(key, StreamRestorer(active))
                        fn["arguments"] = restored(restorer, fn["arguments"])
                if choice.get("finish_reason"):
                    text, calls = flush_choice(index)
                    if text:
                        delta["content"] = (delta.get("content") or "") + text
                    if calls:
                        delta["tool_calls"] = [*(delta.get("tool_calls") or []), *calls]
                choice["delta"] = delta
            if first:
                chunk["adbi_gateway"] = extension
                first = False
            last_id = chunk.get("id") or last_id
            frame = _sse(chunk)
            sent = now()
            yield frame
            downstream += now() - sent
        tail: list[dict[str, Any]] = []
        for index in sorted({*content, *(k[0] for k in arguments)}):
            text, calls = flush_choice(index)
            rest: dict[str, Any] = {}
            if text:
                rest["content"] = text
            if calls:
                rest["tool_calls"] = calls
            if rest:
                tail.append({"index": index, "delta": rest, "finish_reason": None})
        if tail or first:
            final: dict[str, Any] = {
                "object": "chat.completion.chunk",
                "model": model,
                "choices": tail,
            }
            if first:
                final["adbi_gateway"] = extension
            frame = _sse(final)
            sent = now()
            yield frame
            downstream += now() - sent
        if timing is not None:
            settle()
            # One empty choice: clients that read chunk.choices[0] keep working.
            yield _sse(
                {
                    "id": last_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "adbi_gateway": {**extension, "timing_ms": timing.as_ms()},
                }
            )
        yield b"data: [DONE]\n\n"
    except GatewayError as exc:
        outcome = "error"
        yield _sse(exc.body())
        yield b"data: [DONE]\n\n"
    except httpx.HTTPError as exc:
        outcome = "error"
        yield _sse(_network_error(exc, upstream).body())
        yield b"data: [DONE]\n\n"
    finally:
        await response.aclose()
        await client.aclose()
        settle()
        if on_done is not None:
            on_done(outcome)


def extension(
    upstream: Upstream,
    model: str,
    mask: MaskResult,
    guardrails: dict[str, Any] | None,
    dropped_params: list[str] | None = None,
    timing: Timing | None = None,
    policy: PolicyOutcome | None = None,
) -> dict[str, Any]:
    """``adbi_gateway`` response extension: counts and durations, never values."""
    ext: dict[str, Any] = {
        "upstream": upstream.name,
        "model": model,
        "masked_counts": dict(sorted(mask.counts.items())),
        "masked_total": sum(mask.counts.values()),
    }
    if mask.operators:
        ext["masked_by_operator"] = dict(sorted(mask.operator_counts.items()))
    if guardrails is not None:
        ext["guardrails"] = guardrails
    if policy is not None:
        ext["policy"] = policy.view()
    if dropped_params:
        ext["dropped_params"] = dropped_params
    if timing is not None:
        ext["timing_ms"] = timing.as_ms()
    return ext


def input_text(messages: Sequence[dict[str, Any]]) -> str:
    return "\n".join(_text_of(m.get("content")) for m in messages)
