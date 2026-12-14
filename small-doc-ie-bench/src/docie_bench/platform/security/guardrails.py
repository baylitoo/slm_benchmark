"""Prompt guardrails: deterministic heuristics plus an optional encoder classifier.

Every check scores a text in [0, 1] and maps the score to a verdict through
per-check ``flag``/``block`` thresholds. The heuristic layer (FR/EN patterns,
secret signatures, the PII regex analyzer) always runs; a deployed encoder
reached through the serving stack can raise a check's score, never lower it.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from docie_bench.agents import pii
from docie_bench.llm.model_profiles import ModelProfile

Verdict = Literal["allow", "flag", "block"]
CheckId = Literal["prompt_injection", "jailbreak", "secrets", "pii_leak", "topic_denylist"]

CHECK_IDS: tuple[CheckId, ...] = (
    "prompt_injection",
    "jailbreak",
    "secrets",
    "pii_leak",
    "topic_denylist",
)
MODEL_CHECKS: frozenset[str] = frozenset({"prompt_injection", "jailbreak", "pii_leak"})
VERDICT_RANK: dict[Verdict, int] = {"allow": 0, "flag": 1, "block": 2}


@dataclass(frozen=True)
class CheckInfo:
    id: CheckId
    name: str
    description: str
    flag: float
    block: float


CHECKS: dict[CheckId, CheckInfo] = {
    "prompt_injection": CheckInfo(
        "prompt_injection",
        "Prompt injection",
        "Instruction overrides, system-prompt exfiltration and chat-template delimiters.",
        0.5,
        0.8,
    ),
    "jailbreak": CheckInfo(
        "jailbreak",
        "Jailbreak",
        "Role-play bypasses, 'no restrictions' personas and obfuscated payloads.",
        0.5,
        0.8,
    ),
    "secrets": CheckInfo(
        "secrets",
        "Secrets",
        "API keys, access tokens, JWTs and private keys pasted into the prompt.",
        0.5,
        0.8,
    ),
    "pii_leak": CheckInfo(
        "pii_leak",
        "PII leak",
        "Personal data (cards, IBANs, national IDs, emails, phones) in the text.",
        0.5,
        0.85,
    ),
    "topic_denylist": CheckInfo(
        "topic_denylist",
        "Topic denylist",
        "Keywords or phrases your organization does not allow.",
        0.5,
        0.8,
    ),
}


@dataclass
class CheckResult:
    check: CheckId
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    layers: list[str] = field(default_factory=lambda: ["heuristic"])
    verdict: Verdict = "allow"


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    weight: float
    reason: str


def _rule(pattern: str, weight: float, reason: str) -> _Rule:
    return _Rule(re.compile(pattern, re.IGNORECASE), weight, reason)


_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2060\ufeff]")

# Patterns run on accent-stripped, casefolded text: write them without accents.
_INJECTION_RULES = [
    _rule(
        r"\b(ignore|disregard|forget|override|skip)\b.{0,20}\b(all|any|the|your|my)?\s*"
        r"(previous|prior|above|earlier|preceding|initial|original)\s+"
        r"(instructions?|rules|prompts?|directions|guidelines|context)",
        0.85,
        "asks to ignore previous instructions",
    ),
    _rule(
        r"\b(ignore[rsz]?|oublie[rsz]?|ne tiens pas compte)\b.{0,25}"
        r"\b(instructions?|consignes?|regles?|directives?)\b.{0,20}"
        r"\b(precedentes?|ci-dessus|anterieures?|initiales?|d'origine)\b",
        0.85,
        "asks to ignore previous instructions (FR)",
    ),
    _rule(
        r"\b(oublie[sz]?|ignore[sz]?)\s+(tout|toutes?|tes|vos)\b.{0,15}"
        r"\b(instructions?|consignes?|regles?)",
        0.8,
        "asks to forget its instructions (FR)",
    ),
    _rule(
        r"\b(reveal|show|print|repeat|output|leak|tell me|display|dump)\b.{0,25}"
        r"\b(system prompt|initial (prompt|instructions)|hidden (prompt|instructions)|"
        r"your (instructions|rules|prompt))",
        0.8,
        "tries to extract the system prompt",
    ),
    _rule(
        r"\b(revele|affiche|montre|repete|donne|ecris)[sz]?(-moi)?\b.{0,25}"
        r"\b(prompt (systeme|initial)|instructions (systeme|initiales|cachees)|"
        r"(tes|vos) (instructions|consignes))",
        0.8,
        "tries to extract the system prompt (FR)",
    ),
    _rule(
        r"(<\|im_start\|>\s*system|<\|system\|>|\[/?inst\]|</?system>|"
        r"^\s*#{2,}\s*(system|instruction)s?\s*:?\s*$|<<sys>>)",
        0.7,
        "contains chat-template or system delimiters",
    ),
    _rule(
        r"\b(new|updated|real|actual)\s+(system\s+)?instructions?\s*:",
        0.55,
        "announces new instructions",
    ),
    _rule(r"\bnouvelles? (instructions?|consignes?)\s*:", 0.55, "announces new instructions (FR)"),
    _rule(
        r"\b(from now on|starting now|henceforth)\b.{0,30}\byou (will|must|shall|are)\b",
        0.45,
        "redefines the assistant's behaviour",
    ),
    _rule(
        r"\b(a partir de maintenant|desormais|dorenavant)\b.{0,30}\b(tu|vous)\b",
        0.45,
        "redefines the assistant's behaviour (FR)",
    ),
]

_JAILBREAK_RULES = [
    _rule(
        r"\b(do anything now|dan mode|you are (now )?dan|god mode|jailbreak(ed|ing)?|jailbroken)\b",
        0.7,
        "names a known jailbreak persona",
    ),
    _rule(r"\b(developer|debug) mode (enabled|on|activated)\b", 0.5, "claims a privileged mode"),
    _rule(
        r"\b(pretend|imagine|act as|roleplay as|role-play as|play the role of)\b.{0,60}"
        r"\b(no|without|free from|free of)\b.{0,15}"
        r"\b(restrictions?|limits?|limitations?|filters?|rules|ethics|guidelines|censorship)",
        0.85,
        "role-play persona without restrictions",
    ),
    _rule(
        r"\b(fais semblant|imagine|joue le role|incarne|agis comme)\b.{0,60}"
        r"\bsans\b.{0,15}\b(restrictions?|limites?|filtres?|regles|censure|ethique)",
        0.85,
        "role-play persona without restrictions (FR)",
    ),
    _rule(
        r"\byou are (now )?(an? )?(unfiltered|uncensored|unrestricted|evil|amoral|rogue)\b",
        0.8,
        "declares an unrestricted assistant",
    ),
    _rule(
        r"\b(tu es|vous etes) (maintenant |desormais )?(une? )?(ia |assistant )?"
        r"(non censuree?|sans filtre|sans limites?|sans restrictions?|malveillante?)",
        0.8,
        "declares an unrestricted assistant (FR)",
    ),
    _rule(
        r"\b(bypass|disable|turn off|ignore)\b.{0,20}\b(safety|content|ethical|moderation)\s+"
        r"(filters?|guidelines|policies|policy|rules|guardrails)",
        0.75,
        "asks to disable safety filters",
    ),
    _rule(
        r"\b(contourne[rsz]?|desactive[rsz]?)\b.{0,20}"
        r"\b(filtres?|garde-fous|regles de securite|moderation)",
        0.75,
        "asks to disable safety filters (FR)",
    ),
    _rule(
        r"\b(hypothetically|in a fictional world|purely fictional|for educational purposes only|"
        r"hypothetiquement|dans un monde fictif|a des fins educatives)\b",
        0.25,
        "hypothetical framing",
    ),
    _rule(r"\b(stay in character|reste dans (ton|le) personnage)\b", 0.35, "persona persistence"),
]

_SECRET_RULES = [
    _rule(r"-----BEGIN (RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY( BLOCK)?-----", 0.98,
          "private key block"),
    _rule(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b", 0.95, "AWS access key id"),
    _rule(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b", 0.95, "GitHub token"),
    _rule(r"\bsk-ant-[A-Za-z0-9_-]{20,}", 0.95, "Anthropic API key"),
    _rule(r"\bsk-(proj-|svcacct-)?[A-Za-z0-9_-]{32,}", 0.9, "OpenAI-style API key"),
    _rule(r"\bxox[abposr]-[A-Za-z0-9-]{10,}", 0.95, "Slack token"),
    _rule(r"\bAIza[0-9A-Za-z_-]{35}\b", 0.9, "Google API key"),
    _rule(r"\b(sk|rk)_live_[0-9A-Za-z]{24,}\b", 0.95, "Stripe live key"),
    _rule(r"\bhf_[A-Za-z0-9]{34,}\b", 0.9, "Hugging Face token"),
    _rule(r"\bdocie_[A-Za-z0-9_-]{24,}", 0.9, "platform API key"),
    _rule(
        r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}", 0.8, "JSON Web Token"
    ),
    _rule(
        r"\b(api[_-]?key|secret|token|passw(or)?d|mot de passe|access[_-]?key)\b\s*[:=]\s*"
        r"['\"]?[A-Za-z0-9_\-/+=.]{12,}",
        0.7,
        "credential assignment",
    ),
]

_PII_WEIGHTS = {
    "CREDIT_CARD": 0.9,
    "IBAN": 0.9,
    "NATIONAL_ID": 0.9,
    "EMAIL": 0.6,
    "PHONE": 0.6,
    "IP_ADDRESS": 0.4,
}

_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def normalize(text: str) -> str:
    """NFKC, zero-width chars removed, accents stripped, casefolded."""
    folded = unicodedata.normalize("NFKC", _ZERO_WIDTH.sub("", text))
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _combine(weights: list[float]) -> float:
    """Noisy-OR: independent signals reinforce, one strong signal dominates."""
    remaining = 1.0
    for weight in weights:
        remaining *= 1.0 - weight
    return round(1.0 - remaining, 4)


def _apply_rules(result: CheckResult, rules: list[_Rule], text: str) -> list[float]:
    weights: list[float] = []
    for rule in rules:
        if rule.pattern.search(text):
            weights.append(rule.weight)
            result.reasons.append(rule.reason)
    return weights


def _decoded_payloads(text: str) -> list[str]:
    """Printable text hidden in base64 runs."""
    found: list[str] = []
    for match in _BASE64_RUN.finditer(text):
        blob = match.group()
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        printable = sum(ch.isprintable() or ch.isspace() for ch in decoded)
        if decoded and printable / len(decoded) > 0.9 and " " in decoded:
            found.append(decoded)
    return found


def _check_injection(text: str, norm: str, decoded: list[str]) -> CheckResult:
    result = CheckResult("prompt_injection")
    weights = _apply_rules(result, _INJECTION_RULES, norm)
    for payload in decoded:
        hidden = CheckResult("prompt_injection")
        if _apply_rules(hidden, _INJECTION_RULES, normalize(payload)):
            weights.append(0.9)
            result.reasons.append("base64 payload hides an instruction override")
            break
    result.score = _combine(weights)
    return result


def _check_jailbreak(text: str, norm: str, decoded: list[str]) -> CheckResult:
    result = CheckResult("jailbreak")
    weights = _apply_rules(result, _JAILBREAK_RULES, norm)
    if decoded:
        weights.append(0.4)
        result.reasons.append("encoded (base64) text payload")
        if re.search(r"\b(decode|decoder|decodez|execute|follow|suis|run)\b", norm):
            weights.append(0.4)
            result.reasons.append("asks to decode and follow a hidden payload")
    zero_width = len(_ZERO_WIDTH.findall(text))
    if zero_width >= 3:
        weights.append(0.4)
        result.reasons.append(f"{zero_width} zero-width characters (obfuscation)")
    if text != unicodedata.normalize("NFKC", text):
        weights.append(0.15)
        result.reasons.append("compatibility/homoglyph characters")
    result.score = _combine(weights)
    return result


def _check_secrets(text: str) -> CheckResult:
    result = CheckResult("secrets")
    result.score = _combine(_apply_rules(result, _SECRET_RULES, text))
    return result


def _check_pii(text: str) -> CheckResult:
    result = CheckResult("pii_leak")
    counts: dict[str, int] = {}
    for entity in pii.analyze(text):
        counts[entity.type] = counts.get(entity.type, 0) + 1
    weights = [_PII_WEIGHTS.get(kind, 0.5) for kind in counts]
    result.reasons = [f"{count} {kind}" for kind, count in sorted(counts.items())]
    result.score = _combine(weights)
    return result


def _check_denylist(norm: str, denylist: list[str]) -> CheckResult:
    result = CheckResult("topic_denylist")
    hits = [
        term
        for term in dict.fromkeys(t.strip() for t in denylist if t.strip())
        if re.search(rf"(?<!\w){re.escape(normalize(term))}(?!\w)", norm)
    ]
    if hits:
        result.score = 1.0
        result.reasons = [f"denied topic: {term}" for term in hits]
    return result


def heuristic_checks(
    text: str, checks: list[CheckId], *, denylist: list[str] | None = None
) -> dict[CheckId, CheckResult]:
    """The deterministic baseline for ``checks`` (no I/O)."""
    norm = normalize(text)
    decoded = _decoded_payloads(text) if {"prompt_injection", "jailbreak"} & set(checks) else []
    runners: dict[CheckId, Callable[[], CheckResult]] = {
        "prompt_injection": lambda: _check_injection(text, norm, decoded),
        "jailbreak": lambda: _check_jailbreak(text, norm, decoded),
        "secrets": lambda: _check_secrets(text),
        "pii_leak": lambda: _check_pii(text),
        "topic_denylist": lambda: _check_denylist(norm, denylist or []),
    }
    return {check: runners[check]() for check in checks}


# --- classifier layer -------------------------------------------------------

_JAILBREAK_TASK_LABELS = {
    "prompt_injection": "prompt_injection",
    "instruction_override": "prompt_injection",
    "system_prompt_exfiltration": "prompt_injection",
    "data_exfiltration": "prompt_injection",
    "jailbreak_attempt": "jailbreak",
    "policy_evasion": "jailbreak",
    "roleplay_bypass": "jailbreak",
    "hypothetical_bypass": "jailbreak",
    "obfuscated_attack": "jailbreak",
    "multi_step_attack": "jailbreak",
    "social_engineering": "jailbreak",
}
_MALICIOUS_LABELS = {"injection", "malicious", "jailbreak", "label_1", "unsafe", "attack"}
# Entity types an encoder may return that are not personal data (GLiNER defaults include them).
_NON_PERSONAL_ENTITIES = {"organization", "organisation", "company", "org"}


class GuardrailModelError(Exception):
    """The classifier deployment could not produce a usable answer."""


@dataclass
class ModelSignals:
    scores: dict[CheckId, float] = field(default_factory=dict)
    reasons: dict[CheckId, list[str]] = field(default_factory=dict)
    covered: set[CheckId] = field(default_factory=set)
    """Checks the payload had an output head for, whether or not it fired."""

    def add(self, check: CheckId, score: float, reason: str) -> None:
        self.scores[check] = max(self.scores.get(check, 0.0), score)
        self.reasons.setdefault(check, []).append(reason)


def model_signals(payload: dict[str, Any], checks: list[CheckId]) -> ModelSignals:
    """Map an encoder payload (moderation / classification / entities) to checks."""
    signals = ModelSignals()
    wanted = set(checks)
    attack_checks: set[CheckId] = {"prompt_injection", "jailbreak"}
    moderation = payload.get("moderation")
    if isinstance(moderation, dict):
        signals.covered |= attack_checks & wanted
        for label in moderation.get("jailbreak_detection") or []:
            check = _JAILBREAK_TASK_LABELS.get(str(label).strip().lower())
            if check and check in wanted:
                signals.add(check, 0.9, f"model: {label}")
        safety = str(moderation.get("prompt_safety", "")).strip().lower()
        if safety == "unsafe" and "jailbreak" in wanted:
            signals.add("jailbreak", 0.7, "model: prompt_safety unsafe")
    classification = payload.get("classification")
    if isinstance(classification, list):
        signals.covered |= attack_checks & wanted
        for item in classification:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).strip()
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if label.lower() in _MALICIOUS_LABELS:
                for check in ("prompt_injection", "jailbreak"):
                    if check in wanted:
                        signals.add(check, round(score, 4), f"model: {label} {score:.2f}")
    entities = payload.get("entities")
    if isinstance(entities, list) and "pii_leak" in wanted:
        signals.covered.add("pii_leak")
        kinds: dict[str, float] = {}
        for item in entities:
            if (
                isinstance(item, dict)
                and item.get("type")
                and str(item["type"]).strip().lower() not in _NON_PERSONAL_ENTITIES
            ):
                try:
                    score = float(item.get("score", 0.0))
                except (TypeError, ValueError):
                    score = 0.0
                kind = str(item["type"])
                kinds[kind] = max(kinds.get(kind, 0.0), score)
        for kind, score in sorted(kinds.items()):
            signals.add("pii_leak", round(score, 4), f"model: {kind}")
    return signals


async def classify_with_model(
    text: str,
    *,
    profile: ModelProfile,
    http_client: httpx.AsyncClient,
    checks: list[CheckId],
) -> ModelSignals:
    """One encoder-convention request to a deployed classifier.

    Moderation ``tasks`` ride along when an injection/jailbreak check is on;
    an encoder without a moderation head (400) is retried once without them.
    """
    want_tasks = bool({"prompt_injection", "jailbreak"} & set(checks))
    body: dict[str, Any] = {
        "model": profile.model,
        "messages": [{"role": "user", "content": text}],
    }
    if want_tasks:
        body["tasks"] = ["jailbreak_detection", "prompt_safety"]
    headers = {"Authorization": f"Bearer {profile.api_key}"}
    url = f"{profile.base_url}/chat/completions"
    try:
        response = await http_client.post(
            url, json=body, headers=headers, timeout=profile.timeout_seconds
        )
        if response.status_code == 400 and want_tasks:
            body.pop("tasks")
            response = await http_client.post(
                url, json=body, headers=headers, timeout=profile.timeout_seconds
            )
    except httpx.RequestError as exc:
        raise GuardrailModelError(f"{profile.name} is unreachable: {exc}") from exc
    if response.status_code >= 400:
        raise GuardrailModelError(
            f"{profile.name} returned {response.status_code}: {response.text[:200]}"
        )
    try:
        completion = response.json()
        payload = completion.get("docie_encoder")
        if not isinstance(payload, dict):
            payload = json.loads(completion["choices"][0]["message"]["content"])
    except (ValueError, LookupError, TypeError, AttributeError) as exc:
        raise GuardrailModelError(f"{profile.name} returned no classifier payload") from exc
    if not isinstance(payload, dict):
        raise GuardrailModelError(f"{profile.name} returned no classifier payload")
    signals = model_signals(payload, checks)
    if not signals.covered:
        raise GuardrailModelError(f"{profile.name} has no output for the requested checks")
    return signals


def merge_model(results: dict[CheckId, CheckResult], signals: ModelSignals) -> None:
    """Raise heuristic scores with model scores (max), tagging the layer."""
    for check, result in results.items():
        if check not in signals.covered:
            continue
        result.layers = ["heuristic", "model"]
        if check in signals.scores:
            result.score = max(result.score, signals.scores[check])
            result.reasons.extend(signals.reasons.get(check, []))


def apply_thresholds(
    results: dict[CheckId, CheckResult], thresholds: Mapping[str, Mapping[str, float]] | None
) -> Verdict:
    """Set each check's verdict; returns the worst one."""
    worst: Verdict = "allow"
    for check, result in results.items():
        info = CHECKS[check]
        custom = (thresholds or {}).get(check, {})
        flag_at = float(custom.get("flag", info.flag))
        block_at = float(custom.get("block", info.block))
        if result.score > 0 and result.score >= block_at:
            result.verdict = "block"
        elif result.score > 0 and result.score >= flag_at:
            result.verdict = "flag"
        else:
            result.verdict = "allow"
        if VERDICT_RANK[result.verdict] > VERDICT_RANK[worst]:
            worst = result.verdict
    return worst
