"""Fill the model and schema a plan left empty, from what this platform runs.

The planner names steps and wires them; which deployment or schema a step
uses is a fact about this platform, not something to ask a small model to
guess. A required ``model`` gets a live deployment of the right kind (the
one another step of the same kind already uses, for consistency); a required
``schema`` gets a known schema only when exactly one is named like the step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from docie_bench.platform.workflows.step_catalog import StepKindInfo

# Words that say nothing about the document type.
_GENERIC = frozenset(
    {"data", "doc", "docs", "document", "documents", "extract", "extracted", "fields", "file",
     "info", "parse", "parsed", "result", "results", "step", "text", "the", "output"}
)


@dataclass
class Inventory:
    """Live deployments by what a step can use them for, best first; known schemas."""

    models: dict[str, list[str]] = field(default_factory=dict)
    schemas: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t and t not in _GENERIC}


def inventory() -> Inventory:
    """What this platform runs right now. Blocking: reads the catalog and the DB."""
    from docie_bench.platform.workflows import assistant
    from docie_bench.schemas.extraction import SCHEMA_REGISTRY
    from docie_bench.serving.model_store import FAMILIES, TemplateDelivery
    from docie_bench.studio.dynamic_schemas import list_dynamic_schemas

    chat_models = assistant.local_chat_models()
    default = assistant.pick_default(chat_models)
    chat = [m["deployment"] for m in chat_models]
    if default is not None:
        chat.remove(default["deployment"])
        chat.insert(0, default["deployment"])
    extractors, embedders, speech = [], [], []
    try:
        records = assistant._live_records()
    except Exception:  # noqa: BLE001 - no serving catalog: nothing to offer
        records = []
    for record in records:
        name = record.spec.name
        alias = getattr(record.spec.launch, "alias", None)
        family = FAMILIES.get(assistant._family_of(name, alias) or "")
        if family is None:
            continue
        if family.transcription:
            speech.append(name)
        elif family.embedding or family.dense_embedding:
            embedders.append(name)
        elif family.template_delivery != TemplateDelivery.OPENAI_JSON_SCHEMA and not (
            family.analyzer or family.reranker or family.decision or family.multi_vector
        ):
            extractors.append(name)  # purpose-built extractors (NuExtract)
    try:
        saved = [str(s["name"]) for s in list_dynamic_schemas()]
    except Exception:  # noqa: BLE001 - no database: built-in schemas only
        saved = []
    return Inventory(
        models={
            "chat": chat,
            "extract": sorted(extractors) + chat,
            "embed": sorted(embedders),
            "transcribe": sorted(speech),
        },
        schemas=sorted({*SCHEMA_REGISTRY, *saved}),
    )


def _schema_for(step: dict[str, Any], schemas: list[str]) -> str | None:
    wanted = _tokens(str(step.get("id", "")))
    scored = [(len(wanted & _tokens(name)), name) for name in schemas]
    best = max((score for score, _ in scored), default=0)
    matches = [name for score, name in scored if score == best]
    return matches[0] if best > 0 and len(matches) == 1 else None


def prefill(
    payload: dict[str, Any], kinds: list[StepKindInfo], stock: Inventory
) -> list[dict[str, Any]]:
    """Fill empty required ``model``/``schema`` params in place; what was filled."""
    by_kind = {info.kind: info for info in kinds}
    steps = payload.get("steps") or []
    used: dict[str, str] = {}
    for step in steps:
        current = (step.get("params") or {}).get("model")
        if isinstance(current, str) and current:
            used.setdefault(step.get("kind", ""), current)
    filled: list[dict[str, Any]] = []
    for step in steps:
        info = by_kind.get(step.get("kind", ""))
        if info is None:
            continue
        params = step.setdefault("params", {})
        for param in info.params:
            if not param.required or params.get(param.name) not in (None, ""):
                continue
            value: str | None = None
            reason = ""
            if param.picker in ("model", "speech_model"):
                kind = info.kind
                if kind in used:
                    value, reason = used[kind], f"same model as the other {kind} steps"
                elif stock.models.get(kind):
                    value = stock.models[kind][0]
                    reason = f"a {kind} model running on this platform"
                    used[kind] = value
            elif param.picker == "schema":
                value = _schema_for(step, stock.schemas)
                reason = "the schema named like this step"
            if value is not None:
                params[param.name] = value
                filled.append(
                    {"step": step.get("id"), "param": param.name, "value": value, "reason": reason}
                )
    return filled
