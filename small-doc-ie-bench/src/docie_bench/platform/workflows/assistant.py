"""Workflow assistant: a natural-language request becomes a validated
WorkflowSpec.

Pipeline (the same for a local small model and a frontier upstream, so their
results compare):

1. prompt built from the live step catalog + 2 few-shot templates
   (``assistant_prompts``);
2. the model writes a *plan*, constrained to the plan JSON schema when the
   deployment's family supports it;
3. ``compile_plan`` turns the plan into a spec, applying deterministic fixes
   (ids, kind/param names, types, refs, ``needs``, default inputs);
4. ``evaluate`` runs what Save runs (``validate_workflow`` + ``egress_issues``)
   plus the real ``when`` parser. Findings a model can fix go back to it, up to
   ``max_repairs`` times; values only the user knows (schema, connector, agent,
   model names, URLs) are never sent back, they are listed for the user.

"valid" means no model-fixable finding; "complete" means no finding at all.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Annotated, Any, Literal, Protocol

from fastapi import HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field, ValidationError

from docie_bench.platform.workflows import assistant_prompts as prompts
from docie_bench.platform.workflows import conditions
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.step_catalog import StepKindInfo, StepParam
from docie_bench.platform.workflows.validation import (
    RESERVED_NAMES,
    egress_issues,
    resolve_needs,
    validate_workflow,
)
from docie_bench.security import TenantContext
from docie_bench.telemetry import CONTENT_TYPE_LATEST  # noqa: F401  (metrics dir bootstrap)

logger = logging.getLogger(__name__)

SURFACE = "workflow_assistant"
MODEL_ENV = "DOCIE_WORKFLOW_ASSISTANT_MODEL"
ANTHROPIC_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")
PLAN_TOOL = "submit_workflow_plan"
MIN_OUTPUT_TOKENS = 2048
_DEFAULT_LOCAL = re.compile(r"lfm[-_.]?3.*1[._-]?7b", re.IGNORECASE)
_SIZE = re.compile(r"(?<![a-z0-9])(\d+(?:[._]\d+)?)([bm])(?![a-z])", re.IGNORECASE)
_CONSTRAINED_STYLES = frozenset(
    {"openai_json_schema", "llamacpp_schema", "json_object", "vllm_guided_json",
     "vllm_structured_outputs"}
)

REQUESTS = Counter(
    "docie_workflow_assistant_requests_total",
    "Workflow assistant requests",
    ["source", "model", "valid_first_try", "final_valid"],
)
ATTEMPTS = Histogram(
    "docie_workflow_assistant_attempts",
    "Model calls per workflow assistant request",
    ["source", "model"],
    buckets=(1, 2, 3, 4, 5, 6),
)
LATENCY = Histogram(
    "docie_workflow_assistant_latency_seconds",
    "Workflow assistant latency",
    ["source", "model"],
    buckets=(1, 2, 5, 10, 20, 40, 80, 160, 320),
)


class AssistantError(Exception):
    """A refusal with an HTTP status, a machine code and, when the user can
    fix it elsewhere, the page to go to (``catalog`` or ``gateway``)."""

    def __init__(
        self, message: str, *, status_code: int, code: str, action: str | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.action = action

    def body(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "action": self.action}


# --- request ------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class LocalChoice(BaseModel):
    source: Literal["local"] = "local"
    deployment: str | None = None


class FrontierChoice(BaseModel):
    source: Literal["frontier"]
    upstream: str
    model: str | None = None


class AssistantOptions(BaseModel):
    max_repairs: int = Field(default=3, ge=0, le=5)
    examples: int = Field(default=2, ge=0, le=3)


class AssistantRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    current_spec: dict[str, Any] | None = None
    model: Annotated[LocalChoice | FrontierChoice, Field(discriminator="source")] = Field(
        default_factory=LocalChoice
    )
    options: AssistantOptions = Field(default_factory=AssistantOptions)
    stream: bool = True


# --- compile: plan -> spec ------------------------------------------------------


@dataclass
class Compiled:
    payload: dict[str, Any]
    fixes: list[str] = field(default_factory=list)
    # Model-fixable findings the compiler could not repair (unknown kind...).
    issues: list[str] = field(default_factory=list)


_KIND_ALIASES = {
    "ocr": "parse", "read": "parse", "parsing": "parse", "split": "chunk",
    "chunking": "chunk", "embedding": "embed", "embeddings": "embed",
    "extraction": "extract", "pii": "pii_detect", "detect_pii": "pii_detect",
    "pii_detection": "pii_detect", "mask": "anonymize", "anonymise": "anonymize",
    "anonymization": "anonymize", "redact": "anonymize", "guardrail": "guardrails",
    "llm": "chat", "prompt": "chat", "summarize": "chat", "webhook": "http",
    "request": "http", "send": "deliver", "email": "deliver", "delivery": "deliver",
    "wait": "delay", "sleep": "delay", "if": "condition", "branch": "condition",
}
_REF = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\}\}")
_BARE_REF = re.compile(r"(?<![{\w.])((?:steps|input)\.[A-Za-z0-9_.-]*[A-Za-z0-9_])")


def _slug_id(raw: Any, fallback: str) -> str:
    text = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    text = text or fallback
    if not text[0].isalpha():
        text = f"s_{text}"
    return text[:40]


def slug_name(raw: Any, fallback: str = "assistant-workflow") -> str:
    text = re.sub(r"[^a-z0-9-]+", "-", str(raw or "").strip().lower()).strip("-")
    text = re.sub(r"-{2,}", "-", text)[:63].strip("-")
    if not text or not text[0].isalpha():
        text = fallback
    return f"{text}-flow"[:63] if text in RESERVED_NAMES else text


def _resolve_kind(raw: Any, kinds: dict[str, StepKindInfo]) -> str | None:
    text = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in kinds:
        return text
    alias = _KIND_ALIASES.get(text)
    if alias in kinds:
        return alias
    for info in kinds.values():
        if text == info.label.lower().replace(" ", "_"):
            return info.kind
    close = difflib.get_close_matches(text, list(kinds), n=1, cutoff=0.75)
    return close[0] if close else None


def _coerce(param: StepParam, value: Any) -> Any:
    if param.type == "integer":
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif param.type == "boolean":
        text = value.strip().lower() if isinstance(value, str) else None
        if text in ("true", "yes", "1", "false", "no", "0"):
            return text in ("true", "yes", "1")
    elif param.type == "string_list":
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        if isinstance(value, list):
            return [v if isinstance(v, str) else json.dumps(v) for v in value]
    elif param.type == "select" and isinstance(value, str) and param.options:
        lowered = {o.lower(): o for o in param.options}
        if value.strip().lower() in lowered:
            return lowered[value.strip().lower()]
        close = difflib.get_close_matches(value.lower(), list(lowered), n=1, cutoff=0.6)
        if close:
            return lowered[close[0]]
    elif param.type in ("string", "text", "template"):
        if isinstance(value, dict | list):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return str(value)
    return value


def _rewrite_refs(text: str, ids: dict[str, str]) -> str:
    """Point ``{{...}}`` refs at normalized ids, adding a missing ``steps.``
    or ``output.`` segment (``{{extract.data.total}}`` ->
    ``{{steps.extract.output.data.total}}``)."""

    def fix(match: re.Match[str]) -> str:
        parts = match.group(1).split(".")
        if parts[0] == "step":
            parts[0] = "steps"
        if parts[0] != "steps" and parts[0] != "input" and parts[0].lower() in ids:
            parts = ["steps", *parts]
        if parts[0] == "steps" and len(parts) > 1:
            parts[1] = ids.get(parts[1].lower(), parts[1])
            if len(parts) == 2 or parts[2] != "output":
                parts = [*parts[:2], "output", *parts[2:]]
        return "{{" + ".".join(parts) + "}}"

    return _REF.sub(fix, text)


def _strings_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings_in(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings_in(v)]
    return []


def _map_strings(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    return value


def _condition(raw: Any, ids: dict[str, str]) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if "{{" not in text:
        text = _BARE_REF.sub(lambda m: "{{" + m.group(1) + "}}", text)
        if "{{" not in text:
            # "extract.data.total > 10000": a bare step id at the start.
            head = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z0-9_.-]+)", text)
            if head and head.group(1).lower() in ids:
                text = "{{" + head.group(0) + "}}" + text[head.end() :]
    return _rewrite_refs(text, ids)


def _primary_input(info: StepKindInfo) -> StepParam | None:
    return next((p for p in info.params if p.type == "template"), None)


def _ancestors(needs: dict[str, list[str]], step_id: str) -> set[str]:
    seen: set[str] = set()
    stack = list(needs.get(step_id, []))
    while stack:
        node = stack.pop()
        if node not in seen and node in needs:
            seen.add(node)
            stack.extend(needs[node])
    return seen


def _implicit_needs(
    staged: list[tuple[dict[str, Any], StepKindInfo, str]],
    position: int,
    needs_of: dict[str, list[str]],
    raw: dict[str, Any],
) -> list[str]:
    """``after`` omitted: after the previous step, except around branches. A
    conditional step after a conditional one is its sibling (same needs); an
    unconditional step after a branch group joins every branch of it."""
    if position == 0:
        return []
    previous_raw, _, previous = staged[position - 1]
    if not str(previous_raw.get("only_if") or previous_raw.get("when") or "").strip():
        return [previous]
    shared = needs_of.get(previous, [])
    if str(raw.get("only_if") or raw.get("when") or "").strip():
        return list(shared)
    group = [
        sid
        for other_raw, _, sid in staged[:position]
        if needs_of.get(sid) == shared
        and str(other_raw.get("only_if") or other_raw.get("when") or "").strip()
    ]
    return group or [previous]


def compile_plan(
    plan: dict[str, Any],
    kinds: list[StepKindInfo],
    current: WorkflowSpec | None = None,
    fallback_name: str = "assistant-workflow",
    mentioned: str | None = None,
) -> Compiled:
    """``mentioned`` (the user's words + the current spec): when given, a
    connector, schema, agent or model name or a URL found nowhere in it is
    treated as invented and left for the user to fill in."""
    by_kind = {info.kind: info for info in kinds}
    out = Compiled(payload={})
    raw_steps = plan.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        out.issues.append('"steps" must be a non-empty list of steps')
        raw_steps = []
    current_steps = {s.id: s for s in current.steps} if current else {}
    current_values = {
        v.strip().lower()
        for s in current_steps.values()
        for v in s.params.values()
        if isinstance(v, str)
    }

    # Pass 1: kinds and ids.
    staged: list[tuple[dict[str, Any], StepKindInfo, str]] = []
    ids: dict[str, str] = {}
    taken: set[str] = set()
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            out.issues.append(f"step #{index + 1} is not an object")
            continue
        kind = _resolve_kind(raw.get("kind"), by_kind)
        label = raw.get("id") or f"#{index + 1}"
        if kind is None:
            out.issues.append(
                f"step {label!r}: kind {raw.get('kind')!r} does not exist; use one of "
                + ", ".join(by_kind)
            )
            continue
        if kind != raw.get("kind"):
            out.fixes.append(f"step {label!r}: kind {raw.get('kind')!r} read as {kind!r}")
        step_id = base = _slug_id(raw.get("id"), kind)
        suffix = 2
        while step_id in taken:
            step_id = f"{base[:37]}_{suffix}"
            suffix += 1
        if str(raw.get("id") or "") != step_id:
            out.fixes.append(f"step {label!r} renamed {step_id!r}")
        taken.add(step_id)
        ids.setdefault(step_id, step_id)
        ids.setdefault(str(raw.get("id") or step_id).lower(), step_id)
        staged.append((raw, by_kind[kind], step_id))

    # Pass 2: params, order, conditions.
    order = [step_id for _, _, step_id in staged]
    steps: list[dict[str, Any]] = []
    needs_of: dict[str, list[str]] = {}
    for position, (raw, info, step_id) in enumerate(staged):
        after = raw.get("after", raw.get("needs"))
        if isinstance(after, str):
            after = [after]
        if after is None:
            needs = _implicit_needs(staged, position, needs_of, raw)
        else:
            needs = []
            for dep in after if isinstance(after, list) else []:
                key = str(dep).strip().lower()
                target = ids.get(key) or ids.get(_slug_id(key, key))
                if target is None:
                    close = difflib.get_close_matches(key, list(ids), n=1, cutoff=0.8)
                    target = ids[close[0]] if close else None
                if target is None or target == step_id:
                    out.fixes.append(f"step {step_id!r}: dropped unknown 'after' entry {dep!r}")
                elif target not in needs:
                    needs.append(target)
        known = {p.name: p for p in info.params}
        params: dict[str, Any] = {}
        raw_params: dict[str, Any] = raw["params"] if isinstance(raw.get("params"), dict) else {}
        for key, value in raw_params.items():
            if value is None or value == "":
                continue
            name = key if key in known else None
            if name is None:
                close = difflib.get_close_matches(str(key), list(known), n=1, cutoff=0.6)
                if close and close[0] not in raw_params:
                    name = close[0]
                else:
                    templ = [p.name for p in info.params if p.type == "template"]
                    if (
                        isinstance(value, str) and "{{" in value and len(templ) == 1
                        and templ[0] not in raw_params
                    ):
                        name = templ[0]
                if name is None:
                    out.fixes.append(f"step {step_id!r}: dropped unknown param {key!r}")
                    continue
                out.fixes.append(f"step {step_id!r}: param {key!r} read as {name!r}")
            if value == prompts.KEPT or (isinstance(value, str) and prompts.KEPT in value):
                original = current_steps.get(step_id)
                if original is None or name not in original.params:
                    out.fixes.append(f"step {step_id!r}: no kept value for {name!r}")
                    continue
                params[name] = original.params[name]
                continue
            if (
                mentioned is not None
                and (known[name].picker is not None or name == "url")
                and isinstance(value, str)
                and "{{" not in value
                and value.strip().lower() not in mentioned
                and value.strip().lower() not in current_values
            ):
                out.fixes.append(f"step {step_id!r}: {name} {value!r} left for you to fill in")
                continue
            params[name] = _map_strings(
                _coerce(known[name], value), lambda s: _rewrite_refs(s, ids)
            )
        primary = _primary_input(info)
        if primary is not None and primary.name not in params:
            if primary.name == "document" or not needs:
                root = "file" if primary.name == "document" else "text"
                params[primary.name] = f"{{{{input.{root}}}}}"
            elif len(needs) == 1:
                params[primary.name] = f"{{{{steps.{needs[0]}.output}}}}"
            if primary.name in params:
                out.fixes.append(
                    f"step {step_id!r}: {primary.name} wired to {params[primary.name]}"
                )
        when = _condition(raw.get("only_if", raw.get("when")), ids)
        # A ref to an earlier step that is not an ancestor: depend on it.
        needs_of[step_id] = needs
        for text in [*_strings_in(params), when or ""]:
            for ref in re.findall(r"\{\{\s*steps\.([a-z0-9_]+)", text):
                if (
                    ref in order[:position]
                    and ref not in _ancestors(needs_of, step_id)
                ):
                    needs.append(ref)
                    out.fixes.append(f"step {step_id!r} now runs after {ref!r}, which it reads")
        step: dict[str, Any] = {"id": step_id, "kind": info.kind, "params": params, "needs": needs}
        if when:
            step["when"] = when
        steps.append(step)

    name = current.name if current else slug_name(plan.get("name"), fallback_name)
    summary = plan.get("summary")
    description = (
        current.description
        if current and current.description
        else (summary.strip()[:300] if isinstance(summary, str) else "")
    )
    payload: dict[str, Any] = {"name": name, "description": description, "steps": steps}
    if current and current.layout is not None:
        layout = dict(current.layout)
        if isinstance(layout.get("positions"), dict):
            keep = set(order)
            layout["positions"] = {
                k: v for k, v in layout["positions"].items() if k in keep or k.startswith("_")
            }
        payload["layout"] = layout
    out.payload = payload
    return out


# --- evaluate -----------------------------------------------------------------


class Problem(BaseModel):
    path: str
    message: str
    step: str | None = None
    param: str | None = None
    # "model": the assistant can fix it; "user": a value only the user knows.
    fixable: Literal["model", "user"] = "model"

    def for_model(self) -> str:
        where = f"step {self.step!r}" if self.step else self.path
        if self.param:
            where += f" param {self.param!r}"
        return f"{where}: {self.message}"


_PATH = re.compile(r"^steps\[(\d+)\](?:\.params\.([A-Za-z0-9_]+)|\.([a-z_]+))?")


def _user_fill(info: StepKindInfo | None, param: str | None) -> bool:
    if info is None or param is None:
        return False
    spec_param = next((p for p in info.params if p.name == param), None)
    return spec_param is not None and (spec_param.picker is not None or param == "url")


def evaluate(payload: dict[str, Any], kinds: list[StepKindInfo]) -> list[Problem]:
    """What Save checks, plus the real ``when`` parser, classified."""
    by_kind = {info.kind: info for info in kinds}
    spec, report = validate_workflow(payload)
    issues = list(report.errors)
    egress: set[int] = set()
    if spec is not None:
        extra = egress_issues(spec)
        egress = {id(i) for i in extra}
        issues.extend(extra)
    steps = payload.get("steps") or []
    problems: list[Problem] = []
    for issue in issues:
        match = _PATH.match(issue.path)
        step_id = param = None
        info = None
        if match and int(match.group(1)) < len(steps):
            raw = steps[int(match.group(1))]
            step_id, param = raw.get("id"), match.group(2)
            info = by_kind.get(raw.get("kind"))
        user = id(issue) in egress or (issue.message == "is required" and _user_fill(info, param))
        problems.append(
            Problem(
                path=issue.path, message=issue.message, step=step_id, param=param,
                fixable="user" if user else "model",
            )
        )
    for index, raw in enumerate(steps):
        when = raw.get("when")
        if not when or any(p.path == f"steps[{index}].when" for p in problems):
            continue
        try:
            conditions.parse(when)
        except conditions.ConditionError as exc:
            problems.append(
                Problem(
                    path=f"steps[{index}].when", message=f"condition: {exc}", step=raw.get("id")
                )
            )
    return problems


def diff_specs(before: WorkflowSpec | None, after: dict[str, Any]) -> dict[str, list[str]]:
    old: dict[str, dict[str, Any]] = {}
    if before is not None:
        resolved = resolve_needs(before)
        old = {
            s.id: {**s.model_dump(exclude_none=True), "needs": resolved[s.id]}
            for s in before.steps
        }
    new = {s["id"]: s for s in after.get("steps", [])}
    changed = []
    for sid in new.keys() & old.keys():
        a, b = old[sid], new[sid]
        if (a.get("kind"), a.get("params"), a.get("needs"), a.get("when")) != (
            b.get("kind"), b.get("params"), b.get("needs"), b.get("when")
        ):
            changed.append(sid)
    return {
        "added": [sid for sid in new if sid not in old],
        "removed": [sid for sid in old if sid not in new],
        "changed": sorted(changed, key=list(new).index),
    }


def todo_items(
    problems: list[Problem], payload: dict[str, Any], kinds: list[StepKindInfo]
) -> list[dict[str, Any]]:
    by_kind = {info.kind: info for info in kinds}
    kind_of = {s["id"]: s["kind"] for s in payload.get("steps", [])}
    items = []
    for p in problems:
        if p.fixable != "user" or not p.step:
            continue
        info = by_kind.get(kind_of.get(p.step, ""))
        spec_param = (
            next((x for x in info.params if x.name == p.param), None) if info is not None else None
        )
        items.append(
            {
                "step": p.step,
                "param": p.param,
                "picker": spec_param.picker if spec_param else None,
                "help": spec_param.help if spec_param else p.message,
                "message": p.message,
            }
        )
    return items


# --- models -------------------------------------------------------------------


@dataclass
class ModelReply:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


class AssistantModel(Protocol):
    source: str
    name: str
    constrained: bool

    async def generate(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> ModelReply: ...


def _error_text(response: Any) -> str:
    try:
        body = json.loads(response.body)
    except (ValueError, AttributeError):
        return "unknown error"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("type") or "error")
    return str(body.get("detail") or body.get("message") or body)[:300]

def _usage_of(completion: dict[str, Any]) -> tuple[int | None, int | None]:
    raw = completion.get("usage")
    usage: dict[str, Any] = raw if isinstance(raw, dict) else {}
    prompt, done = usage.get("prompt_tokens"), usage.get("completion_tokens")
    return (
        prompt if isinstance(prompt, int) else None,
        done if isinstance(done, int) else None,
    )


class LocalModel:
    """A chat deployment reached through the normal chat resolver."""

    source = "local"

    def __init__(self, profile: Any, tenant: TenantContext, deployment: str) -> None:
        self.profile = profile
        self.tenant = tenant
        self.name = deployment
        self.constrained = profile.response_format_style in _CONSTRAINED_STYLES

    async def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> ModelReply:
        from docie_bench import chat_api
        from docie_bench.llm.reasoning import apply_native_reasoning
        from docie_bench.llm.response_format import build_response_format
        from docie_bench.serving import recency

        profile = self.profile
        body: dict[str, Any] = {
            "model": profile.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max(int(profile.max_tokens or 0), MIN_OUTPUT_TOKENS),
        }
        if self.constrained:
            response_format, extra = build_response_format(
                profile.response_format_style, "workflow_plan", schema
            )
            if response_format is not None:
                body["response_format"] = response_format
            body.update(extra)
        if (profile.options or {}).get("reasoning_during_extraction"):
            apply_native_reasoning(body)
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
            body["reasoning_effort"] = "none"
        headers = {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"}
        started = time.perf_counter()
        completion = await chat_api._post_upstream(
            chat_api._client(),  # type: ignore[attr-defined]
            f"{profile.base_url}/chat/completions",
            headers,
            body,
            profile,
        )
        chat_api._record_usage_outcome(
            profile.name, SURFACE, self.tenant.tenant_id, started, completion,
            self.tenant.api_key_id, node_id=profile.served_by_node,
        )
        if not isinstance(completion, dict):
            raise AssistantError(
                f"{self.name}: {_error_text(completion)}", status_code=502, code="model_error"
            )
        recency.stamp_served_profile(profile.name)
        choice = (completion.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        prompt_tokens, completion_tokens = _usage_of(completion)
        return ModelReply(
            content=str(message.get("content") or ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=choice.get("finish_reason"),
        )


class FrontierModel:
    """A tenant upstream reached through the privacy gateway (masking, egress
    policy, guardrails, audit and restore all apply)."""

    source = "frontier"

    def __init__(self, upstream: str, kind: str, model: str, tenant: TenantContext) -> None:
        self.upstream = upstream
        self.kind = kind
        self.model = model
        self.tenant = tenant
        self.name = f"{upstream}/{model}"
        self.constrained = True

    async def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> ModelReply:
        from docie_bench.platform.security import gateway_api
        from docie_bench.studio import usage_store

        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": 4096}
        if self.kind == "anthropic":
            # Messages API has no response_format: a forced tool carries the schema.
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": PLAN_TOOL,
                        "description": "Submit the workflow plan.",
                        "parameters": schema,
                    },
                }
            ]
            body["tool_choice"] = {"type": "function", "function": {"name": PLAN_TOOL}}
        else:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "workflow_plan", "schema": schema, "strict": False},
            }
        started = time.perf_counter()
        response = await gateway_api.gateway_chat(self.upstream, self.tenant, body)
        if response.status_code >= 300:
            usage_store.record_usage(
                deployment=self.name, surface=SURFACE, tenant_id=self.tenant.tenant_id,
                latency_ms=int((time.perf_counter() - started) * 1000), status="error",
                api_key_id=self.tenant.api_key_id, node_id="",
            )
            text = _error_text(response)
            action = "gateway" if response.status_code in (403, 404) else None
            raise AssistantError(
                f"{self.upstream}: {text}",
                status_code=502 if response.status_code >= 500 else response.status_code,
                code="upstream_error", action=action,
            )
        completion = json.loads(bytes(response.body))
        choice = (completion.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls = message.get("tool_calls") or []
        content = (
            str((calls[0].get("function") or {}).get("arguments") or "")
            if calls
            else str(message.get("content") or "")
        )
        prompt_tokens, completion_tokens = _usage_of(completion)
        usage_store.record_usage(
            deployment=self.name, surface=SURFACE, tenant_id=self.tenant.tenant_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            api_key_id=self.tenant.api_key_id, node_id="",
        )
        finish = choice.get("finish_reason")
        return ModelReply(
            content=content, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            finish_reason="stop" if calls and finish == "tool_calls" else finish,
        )


# --- model listing and selection ----------------------------------------------


def _live_records() -> list[Any]:
    from docie_bench.serving.profile_resolver import _default_live_deployments, _is_live

    return [r for r in _default_live_deployments() if _is_live(r)]


def _family_of(name: str, alias: str | None = None) -> str | None:
    """Family of a deployment. A minted name (``<model>-<hex>``) is not in the
    store index, so its served model (``launch.alias``) is tried too."""
    from docie_bench.serving.profile_resolver import _catalog_family, _store_family

    for key in (name, alias):
        if key:
            family = _store_family(key) or _catalog_family(key)
            if family:
                return family
    return None


def chat_capable(family_name: str | None, name: str) -> bool:
    """Not an embedding, reranker, decision, encoder, extractor or OCR model."""
    from docie_bench.serving.model_store import FAMILIES, TemplateDelivery

    family = FAMILIES.get(family_name or "")
    if family is None:
        return not re.search(r"embed|rerank|colbert|gliner|ocr", name, re.IGNORECASE)
    if (
        family.embedding or family.reranker or family.decision or family.analyzer
        or family.transcription or family.speech
        or family.multi_vector or family.dense_embedding
    ):
        return False
    if family.template_delivery != TemplateDelivery.OPENAI_JSON_SCHEMA:
        return False  # purpose-built extractors (NuExtract)
    ocr = "ocr" in family.name or (family.vision and family.response_format_style == "none")
    return not ocr


def params_billions(*names: str) -> float | None:
    """Parameter count read from a name such as ``lfm3-1.7b-q4_k_m`` or ``LFM2.5-350M``."""
    for text in names:
        leaf = text.replace("\\", "/").rsplit("/", 1)[-1]
        match = _SIZE.search(leaf)
        if match:
            value = float(match.group(1).replace("_", "."))
            return value / 1000 if match.group(2).lower() == "m" else value
    return None


def local_chat_models() -> list[dict[str, Any]]:
    from docie_bench.serving.model_store import FAMILIES

    models = []
    for record in _live_records():
        name = record.spec.name
        launch = record.spec.launch
        family = _family_of(name, getattr(launch, "alias", None))
        if not chat_capable(family, f"{name} {launch.model}"):
            continue
        contract = FAMILIES.get(family or "")
        models.append(
            {
                "source": "local",
                "deployment": name,
                "model": launch.model.replace("\\", "/").rsplit("/", 1)[-1],
                "family": family,
                "params_b": params_billions(name, launch.model),
                "context_length": launch.context_length,
                "constrained": bool(
                    contract and contract.response_format_style in _CONSTRAINED_STYLES
                ),
                "recommended": False,
            }
        )
    return sorted(models, key=lambda m: m["deployment"])


def pick_default(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """``$DOCIE_WORKFLOW_ASSISTANT_MODEL`` (a name or substring) when deployed,
    else LFM3 1.7B, else the largest by parameter count read from the name,
    then by context length."""
    if not models:
        return None
    wanted = os.environ.get(MODEL_ENV, "").strip().lower()
    if wanted:
        for m in models:
            if wanted in m["deployment"].lower() or wanted in m["model"].lower():
                return m
    for m in models:
        if _DEFAULT_LOCAL.search(m["deployment"]) or _DEFAULT_LOCAL.search(m["model"]):
            return m
    lfm3 = [m for m in models if m["family"] == "lfm3"]
    if lfm3:
        return lfm3[0]
    return max(models, key=lambda m: (m["params_b"] or 0.0, m["context_length"] or 0))


def frontier_models(tenant: TenantContext) -> list[dict[str, Any]]:
    from docie_bench.platform.security import gateway_api
    from docie_bench.platform.security import upstreams_store as store

    try:
        views = store.list_upstreams(tenant_id=gateway_api._tenant(tenant))
    except Exception:  # no database: no upstreams to offer
        logger.debug("gateway upstreams unavailable", exc_info=True)
        return []
    options: list[dict[str, Any]] = []
    for view in views:
        allowed = view.get("allowed_models") or []
        if view["kind"] == "anthropic":
            models = [
                m for m in ANTHROPIC_MODELS
                if not allowed or any(fnmatchcase(m, p) for p in allowed)
            ]
        else:
            fixed = [a for a in allowed if not any(c in a for c in "*?[")]
            models = [view["default_model"]] if view.get("default_model") else fixed[:1]
        options.extend(
            {"source": "frontier", "upstream": view["name"], "kind": view["kind"], "model": m}
            for m in models
            if m
        )
    return options


NO_LOCAL_MODEL = (
    "No local chat model is deployed. Deploy one from the Catalog (LFM3 1.7B is "
    "recommended), or pick a frontier model through the privacy gateway."
)


def list_models(tenant: TenantContext) -> dict[str, Any]:
    local = local_chat_models()
    default = pick_default(local)
    if default is not None:
        default["recommended"] = True
    return {
        "local": local,
        "frontier": frontier_models(tenant),
        "default": {"source": "local", "deployment": default["deployment"]} if default else None,
        "default_error": None if default else NO_LOCAL_MODEL,
    }


async def resolve_model(
    choice: LocalChoice | FrontierChoice, tenant: TenantContext
) -> AssistantModel:
    """The model to call, or an ``AssistantError``. Never falls back from
    local to frontier."""
    if isinstance(choice, FrontierChoice):
        from docie_bench.platform.security import gateway_api
        from docie_bench.platform.security import upstreams_store as store

        try:
            view = store.get_upstream(choice.upstream, tenant_id=gateway_api._tenant(tenant))
        except Exception:
            view = None
        if view is None:
            raise AssistantError(
                f"No privacy gateway upstream named {choice.upstream!r}. Add one in the "
                "Privacy gateway to use a frontier model.",
                status_code=404, code="upstream_not_found", action="gateway",
            )
        model = choice.model or (
            ANTHROPIC_MODELS[0] if view["kind"] == "anthropic" else view.get("default_model")
        )
        if not model:
            raise AssistantError(
                f"Upstream {choice.upstream!r} has no default model; pick one.",
                status_code=422, code="model_required", action="gateway",
            )
        allowed = view.get("allowed_models") or []
        if allowed and not any(fnmatchcase(model, p) for p in allowed):
            raise AssistantError(
                f"Model {model!r} is not allowed on upstream {choice.upstream!r}.",
                status_code=403, code="model_not_allowed", action="gateway",
            )
        return FrontierModel(choice.upstream, view["kind"], model, tenant)

    from fastapi.responses import JSONResponse

    from docie_bench import chat_api

    name = choice.deployment
    if not name:
        default = pick_default(local_chat_models())
        if default is None:
            raise AssistantError(
                NO_LOCAL_MODEL, status_code=409, code="no_local_model", action="catalog"
            )
        name = default["deployment"]
    elif not chat_capable(_family_of(name), name):
        raise AssistantError(
            f"{name!r} is not a chat model; pick a chat deployment.",
            status_code=422, code="not_a_chat_model", action="catalog",
        )
    resolved = await chat_api._resolve_or_error(name)
    if isinstance(resolved, JSONResponse):
        if resolved.status_code == 202:
            body = json.loads(bytes(resolved.body))
            raise AssistantError(
                f"{name!r} is starting; retry in about {int(body.get('eta_seconds') or 0)} s.",
                status_code=409, code="model_loading",
            )
        raise AssistantError(
            f"{name!r} is not available: {_error_text(resolved)}",
            status_code=409, code="model_unavailable", action="catalog",
        )
    if resolved.kind != "passthrough":
        raise AssistantError(
            f"{name!r} is not a chat model.", status_code=422, code="not_a_chat_model",
            action="catalog",
        )
    return LocalModel(resolved, tenant, name)


# --- the loop -----------------------------------------------------------------


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_plan(text: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = _THINK.sub("", text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    list_start = cleaned.find("[")
    if list_start != -1 and (start == -1 or list_start < start):
        try:
            steps = json.loads(cleaned[list_start : cleaned.rfind("]") + 1])
            if isinstance(steps, list):
                return {"steps": steps}, ""
        except ValueError:
            pass
    if start == -1 or end <= start:
        return None, "no JSON object found"
    try:
        value = json.loads(cleaned[start : end + 1])
    except ValueError as exc:
        return None, str(exc)
    if not isinstance(value, dict):
        return None, "the answer is not a JSON object"
    return value, ""


def parse_current(payload: dict[str, Any] | None) -> WorkflowSpec | None:
    """The canvas spec, tolerant of an unsaved draft (no name yet, no steps)."""
    if not payload or not payload.get("steps"):
        return None
    data = {k: payload.get(k) for k in ("name", "description", "steps", "layout") if k in payload}
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", str(data.get("name") or "")):
        data["name"] = slug_name(data.get("name"), "draft")
    data["description"] = data.get("description") or ""
    try:
        return WorkflowSpec.model_validate(data)
    except ValidationError as exc:
        raise AssistantError(
            f"current_spec is not a workflow: {exc.errors()[0]['msg']}",
            status_code=422, code="invalid_current_spec",
        ) from exc


def build_messages(
    request: AssistantRequest, current: WorkflowSpec | None, kinds: list[StepKindInfo]
) -> list[dict[str, Any]]:
    users = [m.content for m in request.messages if m.role == "user"]
    latest = users[-1] if users else request.messages[-1].content
    messages: list[dict[str, Any]] = [{"role": "system", "content": prompts.system_prompt(kinds)}]
    messages.extend(prompts.few_shot_messages(latest, request.options.examples))
    parts = []
    if current is not None:
        parts.append(prompts.edit_message(current))
    if len(users) > 1:
        parts.append("Earlier requests:\n" + "\n".join(f"- {u}" for u in users[:-1]))
    parts.append(("Request: " if parts else "") + latest)
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


@dataclass
class _Candidate:
    compiled: Compiled
    problems: list[Problem]
    summary: str

    @property
    def model_problems(self) -> list[Problem]:
        return [p for p in self.problems if p.fixable == "model"]


def _fallback_name(request: AssistantRequest) -> str:
    words = re.findall(r"[a-z]+", request.messages[-1].content.lower())
    return slug_name("-".join([w for w in words if len(w) > 3][:4]))


Event = tuple[str, dict[str, Any]]


async def run(
    request: AssistantRequest,
    model: AssistantModel,
    current: WorkflowSpec | None = None,
    kinds: list[StepKindInfo] | None = None,
    stock: Any = None,
) -> AsyncIterator[Event]:
    """Events: status*, then spec, explanation, problems (or error), usage, done.

    ``stock`` is what the platform runs (``assistant_prefill.Inventory``);
    read live when omitted.
    """
    kinds = kinds if kinds is not None else prompts.catalog()
    schema = prompts.plan_schema(kinds)
    base = build_messages(request, current, kinds)
    mentioned = " ".join(
        [m.content for m in request.messages if m.role == "user"]
        + ([current.model_dump_json()] if current is not None else [])
    ).lower()
    messages = list(base)
    started = time.perf_counter()
    max_repairs = request.options.max_repairs
    attempts, prompt_tokens, completion_tokens = 0, 0, 0
    valid_first_try: bool | None = None
    best: _Candidate | None = None
    failure: str | None = None
    errored = False

    for attempt in range(1, max_repairs + 2):
        if attempt == 1:
            yield "status", {"type": "status", "phase": "thinking"}
        else:
            yield "status", {
                "type": "status", "phase": "repairing", "attempt": attempt - 1, "max": max_repairs,
            }
        try:
            reply = await model.generate(messages, schema)
        except AssistantError as exc:
            failure = exc.message
            errored = True
            yield "error", {"type": "error", **exc.body()}
            break
        except HTTPException as exc:
            failure, errored = str(exc.detail), True
            yield "error", {"type": "error", "code": "refused", "message": failure, "action": None}
            break
        except Exception:
            logger.exception("workflow assistant model call failed")
            failure, errored = "The model call failed unexpectedly.", True
            yield "error", {"type": "error", "code": "model_error", "message": failure,
                            "action": None}
            break
        attempts += 1
        prompt_tokens += reply.prompt_tokens or 0
        completion_tokens += reply.completion_tokens or 0
        if reply.finish_reason == "length":
            failure = "The model ran out of output tokens before finishing the plan."
            valid_first_try = False if valid_first_try is None else valid_first_try
            break
        plan, parse_error = parse_plan(reply.content)
        yield "status", {"type": "status", "phase": "validating", "attempt": attempt}
        if plan is None:
            feedback = [f"the answer is not valid JSON ({parse_error})"]
        else:
            compiled = compile_plan(
                plan, kinds, current, _fallback_name(request), mentioned=mentioned
            )
            problems = [Problem(path="plan", message=m) for m in compiled.issues]
            if compiled.payload["steps"]:
                # Egress checks resolve DNS: keep them off the event loop.
                problems += await asyncio.to_thread(evaluate, compiled.payload, kinds)
            summary = str(plan["summary"]) if isinstance(plan.get("summary"), str) else ""
            candidate = _Candidate(compiled, problems, summary)
            if best is None or len(candidate.model_problems) <= len(best.model_problems):
                best = candidate
            feedback = [p.for_model() for p in candidate.model_problems]
        if valid_first_try is None:
            valid_first_try = not feedback
        if not feedback or attempt > max_repairs:
            break
        messages = [
            *base,
            {"role": "assistant", "content": reply.content[:6000]},
            {"role": "user", "content": prompts.repair_message(feedback)},
        ]

    prefilled: list[dict[str, Any]] = []
    if best is not None and any(p.fixable == "user" for p in best.problems):
        from docie_bench.platform.workflows import assistant_prefill

        try:
            if stock is None:
                stock = await asyncio.to_thread(assistant_prefill.inventory)
            prefilled = assistant_prefill.prefill(best.compiled.payload, kinds, stock)
        except Exception:  # noqa: BLE001 - the plan stands without the fill
            logger.warning("workflow assistant could not prefill models", exc_info=True)
        if prefilled:
            problems = [Problem(path="plan", message=m) for m in best.compiled.issues]
            problems += await asyncio.to_thread(evaluate, best.compiled.payload, kinds)
            best = _Candidate(best.compiled, problems, best.summary)

    final_valid = bool(best and best.compiled.payload["steps"] and not best.model_problems)
    complete = bool(final_valid and best and not best.problems)
    if best is not None and best.compiled.payload["steps"]:
        payload = best.compiled.payload
        yield "spec", {
            "type": "spec",
            "spec": payload,
            "changes": diff_specs(current, payload),
            "valid": final_valid,
            "complete": complete,
            "fixes": best.compiled.fixes,
            "prefilled": prefilled,
        }
        yield "explanation", {
            "type": "explanation",
            "text": best.summary.strip()[:600],
            "steps": [
                {"id": s["id"], "kind": s["kind"], "when": s.get("when")}
                for s in payload["steps"]
            ],
            "todo": todo_items(best.problems, payload, kinds),
        }
        yield "problems", {
            "type": "problems",
            "problems": [p.model_dump() for p in best.problems],
        }
    elif failure is None:
        failure = "The model did not produce a usable plan."
    if failure is not None and not (best and best.compiled.payload["steps"]) and not errored:
        yield "error", {"type": "error", "code": "no_plan", "message": failure, "action": None}
    latency = time.perf_counter() - started
    usage = {
        "type": "usage",
        "model": model.name,
        "source": model.source,
        "constrained": model.constrained,
        "attempts": attempts,
        "valid_first_try": bool(valid_first_try),
        "final_valid": final_valid,
        "complete": complete,
        "latency_ms": int(latency * 1000),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "fixes": len(best.compiled.fixes) if best is not None else 0,
    }
    REQUESTS.labels(
        model.source, model.name, str(bool(valid_first_try)).lower(), str(final_valid).lower()
    ).inc()
    ATTEMPTS.labels(model.source, model.name).observe(attempts)
    LATENCY.labels(model.source, model.name).observe(latency)
    logger.info("workflow_assistant", extra={"assistant_usage": usage})
    yield "usage", usage
    yield "done", {"type": "done"}
