"""Prompt material for the workflow assistant, generated from the live step
catalog: the system prompt, the plan JSON schema, few-shot examples picked
from the template gallery, and the spec -> plan decompiler.

The model never writes a WorkflowSpec. It writes a smaller *plan*::

    {"name": "...", "summary": "...",
     "steps": [{"id": "parse", "kind": "parse", "after": [], "only_if": "",
                "params": {...}}]}

which ``assistant.compile_plan`` turns into a spec.
"""

from __future__ import annotations

import json
import re
from typing import Any

from docie_bench.platform.workflows import step_catalog
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.step_catalog import StepKindInfo, StepParam

# Long param values (inline schemas, long prompts) are shown to the model as
# this marker; the compiler puts the original back.
KEPT = "@kept"
_ELIDE_OVER = 160
_WORD = re.compile(r"[a-zà-ÿ0-9]+")
_STOP_WORDS = frozenset(
    re.findall(
        r"\S+",
        "a an and the to of in on for from with then if else it its is be by or as at "
        "le la les un une des de du et puis si sinon en au aux pour par sur dans avec est",
    )
)


def catalog() -> list[StepKindInfo]:
    """The live catalog (read at call time, so new kinds flow in)."""
    return list(step_catalog.STEP_CATALOG)


# --- plan schema --------------------------------------------------------------


def _param_schema(param: StepParam) -> dict[str, Any]:
    if param.type == "integer":
        return {"type": "integer"}
    if param.type == "boolean":
        return {"type": "boolean"}
    if param.type == "string_list":
        return {"type": "array", "items": {"type": "string"}}
    if param.type == "select" and param.options:
        return {"type": "string", "enum": list(param.options)}
    return {"type": "string"}


def _step_schema(info: StepKindInfo) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "kind": {"type": "string", "enum": [info.kind]},
            "after": {"type": "array", "items": {"type": "string"}},
            "only_if": {"type": "string"},
            "params": {
                "type": "object",
                "properties": {p.name: _param_schema(p) for p in info.params},
                "additionalProperties": False,
            },
        },
        "required": ["id", "kind", "params"],
        "additionalProperties": False,
    }


def plan_schema(kinds: list[StepKindInfo] | None = None) -> dict[str, Any]:
    """JSON schema of a plan: one ``anyOf`` branch per step kind, so a
    constrained decoder cannot emit an unknown kind, param or option."""
    infos = kinds if kinds is not None else catalog()
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "summary": {"type": "string"},
            "steps": {
                "type": "array",
                "minItems": 1,
                "items": {"anyOf": [_step_schema(info) for info in infos]},
            },
        },
        "required": ["name", "summary", "steps"],
        "additionalProperties": False,
    }


# --- system prompt ------------------------------------------------------------


def _param_line(param: StepParam) -> str:
    text = param.name + ("*" if param.required else "")
    if param.type == "select" and param.options:
        text += f" ({'|'.join(param.options)})"
    elif param.type in ("integer", "boolean", "string_list"):
        text += f" ({param.type})"
    return text


def render_catalog(kinds: list[StepKindInfo] | None = None) -> str:
    lines = []
    for info in kinds if kinds is not None else catalog():
        params = ", ".join(_param_line(p) for p in info.params) or "none"
        outputs = ", ".join(o.path for o in info.outputs) or "output"
        lines.append(
            f"- {info.kind}: {info.description} params: {params}. outputs: {outputs}."
        )
    return "\n".join(lines)


RULES = """\
Rules:
1. Answer with ONE JSON object: {"name": ..., "summary": ..., "steps": [...]}. No prose.
2. Each step: "id" (short lowercase snake_case, unique), "kind" (from the list), \
"params" (only the params listed for that kind; * = required), optional "after" \
and "only_if".
3. "after" lists the ids of the steps that must finish first. Omit it to run after \
the previous step. Use [] for a step that starts the workflow.
4. Read data with templates: {{input.file}} is the uploaded document, {{input.text}} \
is input text, {{steps.<id>.output}} or {{steps.<id>.output.<field>}} is an earlier \
step's result (fields = its outputs; extracted fields are under output.data). A step \
may only read steps listed in its "after" chain.
5. "only_if" makes a step conditional: {{steps.extract.output.data.total}} > 10000. \
Operators: == != < <= > >= in, and, or, not. For "if X do A, else do B", give A and B \
the same "after" and opposite conditions (> 10000 and <= 10000).
6. Never invent connector, schema, agent or model names, or URLs: leave the param \
out unless the user gave the value. The user fills them in later.
7. Ids and params in English. "summary": one or two sentences, in the user's language.
8. When a current workflow is given, return the FULL updated plan: keep the ids and \
params of unchanged steps, and keep every "@kept" value exactly as "@kept"."""


def system_prompt(kinds: list[StepKindInfo] | None = None) -> str:
    return (
        "You design document-processing workflows for the ADBI AI Platform. "
        "The user describes a workflow (in English or French); you answer with a plan.\n\n"
        f"Step kinds:\n{render_catalog(kinds)}\n\n{RULES}"
    )


# --- spec -> plan ---------------------------------------------------------------


def _short(value: Any, keep_long: bool) -> Any:
    if isinstance(value, str) and len(value) > _ELIDE_OVER:
        if keep_long:
            return KEPT
        if value.lstrip().startswith("{"):
            try:
                parsed = json.loads(value)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("document_type"), str):
                return parsed["document_type"]
        cut = value[: _ELIDE_OVER - 3]
        if cut.count("{{") > cut.count("}}"):
            cut = cut[: cut.rfind("{{")]
        return cut.rstrip() + "..."
    return value


def spec_to_plan(spec: WorkflowSpec, *, keep_long: bool = True) -> dict[str, Any]:
    """The plan a model would write for ``spec``. With ``keep_long`` a long
    value becomes ``@kept`` (restored on compile); without it, it is shortened
    (few-shot material: an inline schema shows as its document type)."""
    steps: list[dict[str, Any]] = []
    previous: str | None = None
    previous_when = False
    for step in spec.steps:
        item: dict[str, Any] = {"id": step.id, "kind": step.kind}
        implicit = [previous] if previous is not None else []
        needs = list(step.needs) if step.needs is not None else implicit
        # Next to a conditional step an omitted "after" reads as a branch
        # sibling or a join (compile_plan), so the order is spelled out.
        if needs != implicit or previous is None or previous_when or step.when:
            item["after"] = needs
        previous_when = bool(step.when)
        if step.when:
            item["only_if"] = step.when
        item["params"] = {k: _short(v, keep_long) for k, v in step.params.items()}
        steps.append(item)
        previous = step.id
    return {"name": spec.name, "summary": spec.description, "steps": steps}


def plan_json(plan: dict[str, Any]) -> str:
    """Compact, one step per line: cheap in tokens, easy for a small model to copy."""
    head = json.dumps(
        {"name": plan.get("name", ""), "summary": plan.get("summary", "")}, ensure_ascii=False
    )[:-1]
    steps = ",\n".join(json.dumps(s, ensure_ascii=False) for s in plan.get("steps", []))
    return f'{head}, "steps": [\n{steps}\n]}}'


# --- few-shot -----------------------------------------------------------------


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP_WORDS and len(w) > 2}


def _template_words(template: Any) -> set[str]:
    kinds = " ".join(f"{s.kind} {s.id}" for s in template.workflow.steps)
    return _words(
        " ".join(
            (template.title, template.summary, template.description, template.industry, kinds)
        )
    )


def pick_examples(request: str, count: int = 2) -> list[tuple[str, dict[str, Any]]]:
    """``count`` templates closest to ``request`` by word overlap, as
    (request-like text, plan) pairs. Ties keep gallery order."""
    from docie_bench.platform.workflows.templates import TEMPLATES

    wanted = _words(request)
    scored = sorted(
        enumerate(TEMPLATES),
        key=lambda pair: (-len(wanted & _template_words(pair[1])), pair[0]),
    )
    pickers = {
        (info.kind, p.name) for info in catalog() for p in info.params if p.picker is not None
    }
    examples = []
    for _, template in scored[:count]:
        plan = spec_to_plan(template.workflow, keep_long=False)
        plan["summary"] = template.summary
        # Examples follow rule 6: names the user must pick are left out.
        for step in plan["steps"]:
            step["params"] = {
                k: v for k, v in step["params"].items() if (step["kind"], k) not in pickers
            }
        examples.append((template.description, plan))
    return examples


def few_shot_messages(request: str, count: int = 2) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for text, plan in pick_examples(request, count):
        messages.append({"role": "user", "content": text})
        messages.append({"role": "assistant", "content": plan_json(plan)})
    return messages


def edit_message(current: WorkflowSpec) -> str:
    return (
        "Current workflow (edit it; return the full updated plan):\n"
        + plan_json(spec_to_plan(current, keep_long=True))
    )


def repair_message(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        f"That plan has problems:\n{listed}\n"
        "Return the full corrected plan as one JSON object."
    )
