"""Dry runs: which steps write outside the platform, and what they would send."""

from __future__ import annotations

import importlib
import json
import re
from typing import Any

from docie_bench.platform.workflows.contracts import StepSpec

# Kinds that reach outside the platform even when no step catalog says so.
DEFAULT_EXTERNAL_WRITERS = frozenset({"http", "deliver", "agent"})

_SECRET_KEY = re.compile(
    r"authorization|api[-_]?key|(?<!max_)token|secret|password|passwd|cookie|credential|signature",
    re.IGNORECASE,
)
_AUTH_SCHEME = re.compile(r"\b(Bearer|Basic)\s+[^\s\"',]+", re.IGNORECASE)
_URL_USERINFO = re.compile(r"(://)[^/@\s:]+:[^/@\s]+@")
_QUERY_SECRET = re.compile(
    r"([?&](?:api[-_]?key|access_token|token|secret|password|signature|sig|key)=)[^&#\s\"']+",
    re.IGNORECASE,
)
_MASK = "***"
_MAX_STRING = 2000


def external_write_kinds() -> frozenset[str]:
    """The defaults plus every kind the step catalog flags ``writes_external``."""
    kinds = set(DEFAULT_EXTERNAL_WRITERS)
    try:
        catalog = importlib.import_module("docie_bench.platform.workflows.step_catalog")
    except ImportError:
        return frozenset(kinds)
    for info in getattr(catalog, "STEP_CATALOG", []):
        if getattr(info, "writes_external", False):
            kinds.add(str(info.kind))
    return frozenset(kinds)


def writes_external(step: StepSpec, kinds: frozenset[str]) -> bool:
    """An ``agent`` step with ``params.read_only: true`` is treated as a read."""
    if step.kind == "agent" and step.params.get("read_only") is True:
        return False
    return step.kind in kinds


def _mask_text(text: str) -> str:
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict | list):
            return json.dumps(mask_secrets(parsed), ensure_ascii=False)
    text = _AUTH_SCHEME.sub(lambda m: f"{m.group(1)} {_MASK}", text)
    text = _URL_USERINFO.sub(rf"\1{_MASK}@", text)
    text = _QUERY_SECRET.sub(rf"\1{_MASK}", text)
    if len(text) > _MAX_STRING:
        return f"{text[:_MAX_STRING]}... ({len(text)} characters)"
    return text


def mask_secrets(value: Any) -> Any:
    """``value`` with credentials replaced: secret-named keys, auth schemes,
    URL passwords and secret query parameters, also inside JSON strings."""
    if isinstance(value, dict):
        return {
            key: _MASK if _SECRET_KEY.search(str(key)) else mask_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [mask_secrets(item) for item in value]
    if isinstance(value, str):
        return _mask_text(value)
    return value
