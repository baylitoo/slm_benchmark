"""Security policies: the spec, precedence, and a pure evaluation function.

A policy decides, for one request from one API key, which guardrail checks
run (and whether a hit flags or blocks), what happens to PII, which models
may be called and how long the input may be. ``evaluate`` is pure and sync so
any service can call it; encoder-backed checks (GLiNER2 moderation tasks, guard
PII, a text classifier for ``prompt_injection`` / ``jailbreak``) are gathered
first by ``gather_guard_signals`` and passed in.

PII is found by the shared detection service (``detection.detect_regex``), so a
policy sees the same types as the PII, anonymize and gateway surfaces.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, field_validator

from docie_bench.agents import pii
from docie_bench.agents.guard import (
    GuardAnalysisError,
    guard_analyze,
    labels_from_entities,
    moderation_flags,
)
from docie_bench.encoders.server import MODERATION_TASKS
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.security import detection, guardrails

CheckAction = Literal["flag", "block"]
PiiMode = Literal["none", "detect", "anonymize"]
PiiOperator = Literal["replace", "mask", "redact", "hash"]
MatchedBy = Literal["key", "label", "default"]
PII_OPERATORS: tuple[str, ...] = ("replace", "mask", "redact", "hash")
IRREVERSIBLE_OPERATORS = frozenset({"mask", "redact", "hash"})
PII_TYPES: tuple[str, ...] = tuple(detection.REGEX_TYPES)
CLASSIFIER_CHECKS: tuple[guardrails.CheckId, ...] = ("prompt_injection", "jailbreak")

_NAME_PATTERN = r"^[a-z0-9][a-z0-9_.-]{0,63}$"


class CheckRule(BaseModel):
    guardrail: str = Field(min_length=1, max_length=64)
    action: CheckAction = "flag"
    min_verdict: CheckAction = Field(
        default="flag",
        description=(
            "Scored checks (prompt_injection, jailbreak): the guardrail verdict from which "
            "the rule fires. 'flag' fires from the flag threshold up, 'block' only at the "
            "block threshold. Ignored by checks that have no score."
        ),
    )


class PiiRule(BaseModel):
    mode: PiiMode = "none"
    entities: list[str] = Field(default_factory=list, description="Empty = every PII type.")
    operators: dict[str, PiiOperator] = Field(
        default_factory=dict, description="Per-type operator for anonymize; default replace."
    )
    action: CheckAction = Field(default="flag", description="Detect mode: flag or block on a hit.")

    @field_validator("entities")
    @classmethod
    def _known_entities(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(PII_TYPES))
        if unknown:
            raise ValueError(f"unknown PII type(s): {', '.join(unknown)}")
        return value

    @field_validator("operators")
    @classmethod
    def _known_operator_types(cls, value: dict[str, PiiOperator]) -> dict[str, PiiOperator]:
        unknown = sorted(set(value) - set(PII_TYPES))
        if unknown:
            raise ValueError(f"operators name unknown PII type(s): {', '.join(unknown)}")
        return value


class AppliesTo(BaseModel):
    default: bool = Field(default=False, description="Applies to every key of the tenant.")
    key_ids: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list, description="Glob patterns on key labels.")
    surfaces: list[str] = Field(default_factory=list, description="Empty = every surface.")


class PolicySpec(BaseModel):
    name: str = Field(pattern=_NAME_PATTERN)
    description: str = Field(default="", max_length=500)
    enabled: bool = True
    priority: int = Field(default=0, ge=-1000, le=1000)
    applies_to: AppliesTo = Field(default_factory=AppliesTo)
    checks: list[CheckRule] = Field(default_factory=list, max_length=32)
    pii: PiiRule = Field(default_factory=PiiRule)
    allowed_models: list[str] = Field(
        default_factory=list, description="Glob patterns; empty = any model."
    )
    max_input_chars: int | None = Field(default=None, ge=1)
    retain_payloads: bool = Field(
        default=False, description="Whether request/response bodies may be kept in logs."
    )
    guard_model: str | None = Field(
        default=None,
        max_length=200,
        description="Encoder deployment for moderation checks and higher-recall PII.",
    )
    classifier_model: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Text-classifier deployment (Prompt Guard 2, ProtectAI prompt-injection, "
            "GLiClass) scoring the prompt_injection and jailbreak checks on top of the "
            "heuristics. Unset: heuristics only."
        ),
    )


class Finding(BaseModel):
    source: Literal["model", "length", "check", "pii", "guard"]
    name: str
    action: CheckAction
    message: str


class PiiSpan(BaseModel):
    """Where PII was found. Never carries the value."""

    type: str
    start: int
    end: int
    operator: str | None = None


class Decision(BaseModel):
    action: Literal["allow", "flag", "block"]
    policy_id: str | None = None
    policy: str | None = None
    matched_by: MatchedBy | None = None
    surface: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    unavailable_checks: list[str] = Field(default_factory=list)
    pii: list[PiiSpan] = Field(default_factory=list)
    pii_counts: dict[str, int] = Field(default_factory=dict)
    output_text: str | None = Field(
        default=None, description="Anonymized input when the policy rewrites it."
    )
    retain_payloads: bool = True

    @property
    def allowed(self) -> bool:
        return self.action != "block"


# --- checkers ---------------------------------------------------------------

Checker = Callable[[str], str | None]
"""A sync check: returns a short message when it triggers, else None."""

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("DocIE API key", re.compile(r"\bdocie_[0-9a-f]{12}_[A-Za-z0-9_-]{20,}")),
)


def _scored_check(name: str) -> guardrails.CheckId:
    return "jailbreak" if name == "jailbreak" else "prompt_injection"


def _check_secrets(text: str) -> str | None:
    found = [label for label, pattern in _SECRET_PATTERNS if pattern.search(text)]
    return f"credential detected: {', '.join(found)}" if found else None


def find_pii(text: str, entity_types: Sequence[str] | None = None) -> list[pii.PiiEntity]:
    """PII spans from the shared detection service's pattern rules."""
    return [
        pii.PiiEntity(span.type, span.text, span.start, span.end)
        for span in detection.detect_regex(text, entity_types)
    ]


def _check_pii(text: str) -> str | None:
    counts = _count(find_pii(text))
    if not counts:
        return None
    return "PII detected: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))


@dataclass(frozen=True)
class CheckerInfo:
    name: str
    kind: Literal["builtin", "encoder"]
    description: str


def _heuristic_flags(
    text: str,
    check: guardrails.CheckId,
    signals: guardrails.ModelSignals | None = None,
    min_verdict: CheckAction = "flag",
) -> list[str]:
    """Why a scored check fires (empty: it does not).

    The check's default thresholds give a verdict; the rule fires when that
    verdict reaches ``min_verdict``. The first entry names the threshold hit.
    """
    results = guardrails.heuristic_checks(text, [check])
    if signals is not None:
        guardrails.merge_model(results, signals)
    guardrails.apply_thresholds(results, None)
    result = results[check]
    if guardrails.VERDICT_RANK[result.verdict] < guardrails.VERDICT_RANK[min_verdict]:
        return []
    info = guardrails.CHECKS[check]
    threshold = info.block if result.verdict == "block" else info.flag
    return [
        f"score {result.score:.2f} reached the {result.verdict} threshold ({threshold:.2f})",
        *result.reasons[:3],
    ]


def _heuristic_checker(check: guardrails.CheckId) -> Checker:
    def run(text: str) -> str | None:
        flags = _heuristic_flags(text, check)
        return ", ".join(flags) if flags else None

    return run


def operator_replacement(operator: str, entity: pii.PiiEntity) -> str:
    """The text an irreversible operator (mask, redact, hash) leaves for a value."""
    if operator == "mask":
        return _mask(entity.value)
    if operator == "redact":
        return "[REDACTED]"
    digest = hashlib.sha256(entity.value.encode("utf-8")).hexdigest()[:12]
    return f"[{entity.type}:{digest}]"


_CHECKERS: dict[str, Checker] = {
    "secrets": _check_secrets,
    "pii": _check_pii,
    **{check: _heuristic_checker(check) for check in CLASSIFIER_CHECKS},
}
_CHECKER_INFO: dict[str, CheckerInfo] = {
    "secrets": CheckerInfo("secrets", "builtin", "API keys, tokens and private keys in the input."),
    "pii": CheckerInfo("pii", "builtin", "Any personal data (regex detector, checksum-validated)."),
    "prompt_injection": CheckerInfo(
        "prompt_injection",
        "builtin",
        "Attempts to override instructions (heuristics; the classifier model when set).",
    ),
    "jailbreak": CheckerInfo(
        "jailbreak",
        "builtin",
        "Attempts to bypass safety rules (heuristics; the classifier model when set).",
    ),
}


def register_checker(name: str, checker: Checker, *, description: str = "") -> None:
    """Make a sync guardrail available to policies by name."""
    _CHECKERS[name] = checker
    _CHECKER_INFO[name] = CheckerInfo(name, "builtin", description or name)


def checker_catalog() -> list[CheckerInfo]:
    encoder = [
        CheckerInfo(task, "encoder", "GLiNER2 moderation task; needs a guard model.")
        for task in MODERATION_TASKS
    ]
    return [*_CHECKER_INFO.values(), *encoder]


def builtin_checkers() -> Mapping[str, Checker]:
    return dict(_CHECKERS)


# --- precedence -------------------------------------------------------------


@dataclass(frozen=True)
class StoredPolicy:
    id: str
    spec: PolicySpec
    updated_at: dt.datetime


_TIER_RANK: dict[MatchedBy, int] = {"key": 0, "label": 1, "default": 2}


def _match(
    spec: PolicySpec, key_id: str | None, label: str | None
) -> MatchedBy | None:
    target = spec.applies_to
    if key_id and key_id in target.key_ids:
        return "key"
    if label and any(fnmatchcase(label.lower(), p.lower()) for p in target.labels):
        return "label"
    if target.default:
        return "default"
    return None


def select_policy(
    candidates: Sequence[StoredPolicy],
    *,
    key_id: str | None,
    label: str | None,
    surface: str | None = None,
) -> tuple[StoredPolicy, MatchedBy] | None:
    """The one policy that governs a request, or None.

    Precedence: explicit key id > key-label glob > tenant default. Within a
    tier: higher ``priority``, then most recently updated, then id. Disabled
    policies and policies scoped to other surfaces never match.
    """
    ranked: list[tuple[tuple[int, int, float, str], StoredPolicy, MatchedBy]] = []
    for policy in candidates:
        spec = policy.spec
        if not spec.enabled:
            continue
        if surface and spec.applies_to.surfaces and surface not in spec.applies_to.surfaces:
            continue
        tier = _match(spec, key_id, label)
        if tier is None:
            continue
        order = (_TIER_RANK[tier], -spec.priority, -policy.updated_at.timestamp(), policy.id)
        ranked.append((order, policy, tier))
    if not ranked:
        return None
    _, best, tier = min(ranked, key=lambda item: item[0])
    return best, tier


# --- evaluation -------------------------------------------------------------


def _count(entities: Sequence[pii.PiiEntity]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entity in entities:
        counts[entity.type] = counts.get(entity.type, 0) + 1
    return counts


def _mask(value: str) -> str:
    keep = 4 if len(value) > 8 else 0
    return "*" * (len(value) - keep) + value[len(value) - keep :]


def apply_operators(
    text: str, entities: Sequence[pii.PiiEntity], operators: Mapping[str, str]
) -> str:
    """Rewrite each span with its type's operator (default ``replace``)."""
    placeholders: dict[str, str] = {}
    counters: dict[str, int] = {}
    pieces: list[str] = []
    cursor = 0
    for entity in sorted(entities, key=lambda e: e.start):
        operator = operators.get(entity.type, "replace")
        if operator in IRREVERSIBLE_OPERATORS:
            replacement = operator_replacement(operator, entity)
        else:
            replacement = placeholders.get(entity.value, "")
            if not replacement:
                counters[entity.type] = counters.get(entity.type, 0) + 1
                replacement = f"[{entity.type}_{counters[entity.type]}]"
                placeholders[entity.value] = replacement
        pieces.append(text[cursor : entity.start])
        pieces.append(replacement)
        cursor = entity.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def evaluate(
    policy: StoredPolicy | None,
    text: str,
    *,
    model: str | None = None,
    surface: str | None = None,
    matched_by: MatchedBy | None = None,
    checkers: Mapping[str, Checker] | None = None,
    moderation: Mapping[str, list[str]] | None = None,
    pii_entities: Sequence[pii.PiiEntity] | None = None,
) -> Decision:
    """Apply ``policy`` to one input. Pure: no I/O, no globals mutated.

    Order: allowed models, input length, guardrail checks, PII. ``moderation``
    maps an encoder task to its non-benign flags (see ``gather_guard_signals``);
    ``pii_entities`` overrides the regex detector with guard spans. A check
    nothing can run is reported in ``unavailable_checks``; when its action is
    ``block`` it also blocks (fail closed).
    """
    if policy is None:
        return Decision(action="allow", surface=surface)
    spec = policy.spec
    run = checkers if checkers is not None else _CHECKERS
    findings: list[Finding] = []
    unavailable: list[str] = []
    spans: list[PiiSpan] = []
    counts: dict[str, int] = {}
    output_text: str | None = None

    if spec.allowed_models and not (
        model and any(fnmatchcase(model, pattern) for pattern in spec.allowed_models)
    ):
        findings.append(
            Finding(
                source="model",
                name="allowed_models",
                action="block",
                message=f"model {model or '(none)'!r} is not allowed by this policy",
            )
        )

    too_long = spec.max_input_chars is not None and len(text) > spec.max_input_chars
    if too_long:
        findings.append(
            Finding(
                source="length",
                name="max_input_chars",
                action="block",
                message=f"input is {len(text)} characters; the limit is {spec.max_input_chars}",
            )
        )
    else:
        for rule in spec.checks:
            if moderation is not None and rule.guardrail in moderation:
                flags = moderation[rule.guardrail]
                message = ", ".join(flags) if flags else None
            elif checkers is None and rule.guardrail in CLASSIFIER_CHECKS:
                scored = _heuristic_flags(
                    text, _scored_check(rule.guardrail), min_verdict=rule.min_verdict
                )
                message = ", ".join(scored) if scored else None
            elif rule.guardrail in run:
                message = run[rule.guardrail](text)
            else:
                unavailable.append(rule.guardrail)
                if rule.action == "block":
                    findings.append(
                        Finding(
                            source="check",
                            name=rule.guardrail,
                            action="block",
                            message=f"guardrail {rule.guardrail!r} is not available on this server",
                        )
                    )
                continue
            if message:
                findings.append(
                    Finding(
                        source="check", name=rule.guardrail, action=rule.action, message=message
                    )
                )

        if spec.pii.mode != "none":
            wanted = spec.pii.entities or None
            if pii_entities is not None:
                found = [e for e in pii_entities if wanted is None or e.type in wanted]
            else:
                found = find_pii(text, wanted)
            counts = _count(found)
            anonymize = spec.pii.mode == "anonymize"
            spans = [
                PiiSpan(
                    type=e.type,
                    start=e.start,
                    end=e.end,
                    operator=spec.pii.operators.get(e.type, "replace") if anonymize else None,
                )
                for e in found
            ]
            if found and anonymize:
                output_text = apply_operators(text, found, spec.pii.operators)
            elif found:
                summary = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
                findings.append(
                    Finding(
                        source="pii",
                        name="pii",
                        action=spec.pii.action,
                        message=f"PII detected: {summary}",
                    )
                )

    if any(f.action == "block" for f in findings):
        action: Literal["allow", "flag", "block"] = "block"
    elif findings:
        action = "flag"
    else:
        action = "allow"
    return Decision(
        action=action,
        policy_id=policy.id,
        policy=spec.name,
        matched_by=matched_by,
        surface=surface,
        findings=findings,
        unavailable_checks=unavailable,
        pii=spans,
        pii_counts=counts,
        output_text=output_text if action != "block" else None,
        retain_payloads=spec.retain_payloads,
    )


# --- encoder-backed signals ---------------------------------------------------


@dataclass(frozen=True)
class GuardSignals:
    moderation: dict[str, list[str]]
    entities: list[pii.PiiEntity] | None


class PolicyGuardError(RuntimeError):
    """The policy's guard model could not be resolved or did not answer."""


ProfileResolver = Callable[[str], ModelProfile]


def _default_resolver(selector: str) -> ModelProfile:
    from docie_bench.serving.profile_resolver import resolve_extraction_profile

    return resolve_extraction_profile(model_profile=selector)


def _task_flags(task: str, verdict: Any) -> list[str]:
    # ``response_refusal`` labels are refusal/compliance: a refusal is the hit.
    if task == "response_refusal":
        return [f"{task}:refusal"] if str(verdict).strip().lower() == "refusal" else []
    return moderation_flags({task: verdict})


async def gather_guard_signals(
    spec: PolicySpec,
    text: str,
    *,
    http_client: httpx.AsyncClient,
    resolve: ProfileResolver | None = None,
) -> GuardSignals | None:
    """The policy's encoder signals: one guard round-trip for its moderation
    tasks and PII, one classifier round-trip for ``prompt_injection`` /
    ``jailbreak`` when ``classifier_model`` is set.

    None when no model is named or nothing needs one. Raises
    ``PolicyGuardError``; callers fail closed on it.
    """
    guard = await _guard_signals(spec, text, http_client=http_client, resolve=resolve)
    classified = await _classifier_flags(spec, text, http_client=http_client, resolve=resolve)
    if guard is None and classified is None:
        return None
    return GuardSignals(
        moderation={**(guard.moderation if guard else {}), **(classified or {})},
        entities=guard.entities if guard else None,
    )


async def _classifier_flags(
    spec: PolicySpec,
    text: str,
    *,
    http_client: httpx.AsyncClient,
    resolve: ProfileResolver | None = None,
) -> dict[str, list[str]] | None:
    """Per-check flags from heuristics raised by the policy's classifier."""
    rules = {r.guardrail: r for r in spec.checks}
    wanted = [c for c in CLASSIFIER_CHECKS if c in rules]
    if not spec.classifier_model or not wanted:
        return None
    from docie_bench.platform import deployments

    unavailable = f"classifier model {spec.classifier_model!r} is unavailable"
    try:
        profile = (resolve or _default_resolver)(spec.classifier_model)
        signals = await guardrails.classify_with_model(
            text,
            profile=profile,
            http_client=http_client,
            checks=wanted,
            kind=deployments.classifier_kind_for(spec.classifier_model, model=profile.model),
        )
    except Exception as exc:  # noqa: BLE001 - resolver and guard raise unrelated types
        raise PolicyGuardError(unavailable) from exc
    return {
        check: _heuristic_flags(text, check, signals, rules[check].min_verdict)
        for check in wanted
    }


async def _guard_signals(
    spec: PolicySpec,
    text: str,
    *,
    http_client: httpx.AsyncClient,
    resolve: ProfileResolver | None = None,
) -> GuardSignals | None:
    if not spec.guard_model:
        return None
    tasks = [rule.guardrail for rule in spec.checks if rule.guardrail in MODERATION_TASKS]
    wants_pii = spec.pii.mode != "none"
    if not tasks and not wants_pii:
        return None
    # Upstream error text can echo the input or internal endpoints: keep it out
    # of the message, which reaches decisions, simulations and logs.
    unavailable = f"guard model {spec.guard_model!r} is unavailable"
    try:
        profile = (resolve or _default_resolver)(spec.guard_model)
    except Exception as exc:  # noqa: BLE001 - resolver raises several unrelated types
        raise PolicyGuardError(unavailable) from exc
    labels = labels_from_entities(list(spec.pii.entities or pii.PII_TYPES)) if wants_pii else None
    try:
        result = await guard_analyze(
            text,
            guard=profile,
            http_client=http_client,
            labels=labels,
            tasks=tasks or None,
        )
    except GuardAnalysisError as exc:
        raise PolicyGuardError(unavailable) from exc
    moderation = {
        task: _task_flags(task, result.moderation[task])
        for task in tasks
        if task in result.moderation
    }
    return GuardSignals(moderation=moderation, entities=result.entities if wants_pii else None)


async def evaluate_with_guard(
    policy: StoredPolicy | None,
    text: str,
    *,
    model: str | None = None,
    surface: str | None = None,
    matched_by: MatchedBy | None = None,
    http_client: httpx.AsyncClient,
    resolve: ProfileResolver | None = None,
) -> Decision:
    """``evaluate`` after the guard round-trip; a failed guard blocks."""
    if policy is None:
        return Decision(action="allow", surface=surface)
    limit = policy.spec.max_input_chars
    if limit is not None and len(text) > limit:
        return evaluate(policy, text, model=model, surface=surface, matched_by=matched_by)
    try:
        signals = await gather_guard_signals(
            policy.spec, text, http_client=http_client, resolve=resolve
        )
    except PolicyGuardError as exc:
        return Decision(
            action="block",
            policy_id=policy.id,
            policy=policy.spec.name,
            matched_by=matched_by,
            surface=surface,
            findings=[
                Finding(source="guard", name="guard_model", action="block", message=str(exc))
            ],
            retain_payloads=policy.spec.retain_payloads,
        )
    return evaluate(
        policy,
        text,
        model=model,
        surface=surface,
        matched_by=matched_by,
        moderation=signals.moderation if signals else None,
        pii_entities=signals.entities if signals else None,
    )

