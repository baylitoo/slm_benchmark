"""The step kinds the executor runs itself, without a runner.

``condition`` picks a branch::

    {"branches": [{"name": "Pro", "when": "{{input.plan}} == pro"}, ...], "default": "else"}

The branch expressions use the ``when`` grammar (``conditions``) and are tried
in order; the first that holds wins, else the default branch. The output is
``{"branch": "<name>"}``; a step joins a branch with ``needs: [<condition>]``
and ``when: {{steps.<condition>.output.branch}} == <name>``. An expression that
reads a value which does not exist is false.

``delay`` waits ``duration`` ("30s", "15m", "2h", "3d", "1h 30m") before the
steps that need it, at most ``DOCIE_WORKFLOW_MAX_DELAY`` (default 30d).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

from docie_bench.platform.workflows import conditions

DEFAULT_BRANCH = "else"
MAX_BRANCHES = 20
DEFAULT_MAX_DELAY = "30d"
# Without a queue the wait holds the API process, so it stays short.
IN_PROCESS_MAX_DELAY_SECONDS = 60.0

_BRANCH_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")
_BRANCH_REF = re.compile(r"^steps\.([A-Za-z0-9_-]+)\.output\.branch$")
_DURATION_PART = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([smhd])", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


class LogicError(ValueError):
    """A condition or delay step is misconfigured; shown to the user verbatim."""


def parse_duration(value: Any) -> float:
    """Seconds in a duration such as ``90s``, ``15m``, ``2h``, ``3d`` or ``1h 30m``."""
    if not isinstance(value, str) or not value.strip():
        raise LogicError("duration is required, e.g. 30s, 15m, 2h or 3d")
    text = value.strip()
    position = 0
    seconds = 0.0
    while position < len(text):
        part = _DURATION_PART.match(text, position)
        if part is None:
            raise LogicError(
                f"'{text}' is not a duration; write a number and a unit: 30s, 15m, 2h or 3d"
            )
        seconds += float(part.group(1)) * _UNIT_SECONDS[part.group(2).lower()]
        position = part.end()
    if seconds <= 0:
        raise LogicError("duration must be longer than zero")
    return seconds


def max_delay() -> tuple[float, str]:
    """The longest delay a step may ask for, in seconds and as written."""
    configured = os.getenv("DOCIE_WORKFLOW_MAX_DELAY", "").strip()
    if configured:
        try:
            return parse_duration(configured), configured
        except LogicError:
            pass
    return parse_duration(DEFAULT_MAX_DELAY), DEFAULT_MAX_DELAY


def delay_seconds(params: dict[str, Any]) -> float:
    """The wait a ``delay`` step asks for; ``LogicError`` when malformed or too long."""
    seconds = parse_duration(params.get("duration"))
    limit, written = max_delay()
    if seconds > limit:
        raise LogicError(f"a delay of {params.get('duration')} is longer than the {written} limit")
    return seconds


def default_branch(params: dict[str, Any]) -> str:
    name = params.get("default")
    return name.strip() if isinstance(name, str) and name.strip() else DEFAULT_BRANCH


def branch_names(params: dict[str, Any]) -> list[str]:
    """Every branch a condition step can take, the default one last."""
    raw = params.get("branches")
    names = [
        str(branch["name"]).strip()
        for branch in (raw if isinstance(raw, list) else [])
        if isinstance(branch, dict) and isinstance(branch.get("name"), str)
    ]
    return [*names, default_branch(params)]


def branch_issues(params: dict[str, Any]) -> list[tuple[str, str]]:
    """What is wrong with a condition step's params, as ``(param path, message)``."""
    raw = params.get("branches")
    if not isinstance(raw, list) or not raw:
        return [("branches", "needs at least one branch")]
    if len(raw) > MAX_BRANCHES:
        return [("branches", f"takes at most {MAX_BRANCHES} branches")]
    issues: list[tuple[str, str]] = []
    fallback = default_branch(params)
    if not _BRANCH_NAME.fullmatch(fallback):
        issues.append(("default", "takes letters, digits, spaces, dashes and underscores"))
    seen: set[str] = set()
    for index, branch in enumerate(raw):
        where = f"branches[{index}]"
        if not isinstance(branch, dict) or set(branch) - {"name", "when"}:
            issues.append((where, "must be an object with a name and a when expression"))
            continue
        name, when = branch.get("name"), branch.get("when")
        if not isinstance(name, str) or not _BRANCH_NAME.fullmatch(name.strip()):
            issues.append(
                (
                    f"{where}.name",
                    "is required: letters, digits, spaces, dashes and underscores, 40 at most",
                )
            )
        elif name.strip() in seen:
            issues.append((f"{where}.name", f"branch {name.strip()!r} is declared twice"))
        elif name.strip() == fallback:
            issues.append(
                (f"{where}.name", f"{name.strip()!r} is already the name of the default branch")
            )
        else:
            seen.add(name.strip())
        if not isinstance(when, str):
            issues.append((f"{where}.when", "must be an expression"))
            continue
        try:
            conditions.parse(when)
        except conditions.ConditionError as exc:
            issues.append((f"{where}.when", str(exc)))
    return issues


def choose_branch(params: dict[str, Any], resolve: Callable[[str], Any]) -> dict[str, Any]:
    """The first branch whose expression holds, else the default one.

    ``resolve`` returns a reference's value and raises ``LookupError`` when it
    has none: that branch is then false.
    """
    issues = branch_issues(params)
    if issues:
        path, message = issues[0]
        raise LogicError(f"{path} {message}")
    for branch in params["branches"]:
        name = branch["name"].strip()
        node = conditions.parse(branch["when"])
        try:
            values = {path: resolve(path) for path in conditions.references(node)}
        except LookupError:
            continue
        try:
            if conditions.evaluate(node, values.__getitem__):
                return {"branch": name}
        except conditions.ConditionError as exc:
            raise LogicError(f"branch '{name}' ({branch['when']}): {exc}") from exc
    return {"branch": default_branch(params)}


def branch_targets(node: conditions.Node) -> list[tuple[str, str]]:
    """``(step id, branch name)`` for every ``{{steps.<id>.output.branch}}``
    compared with a literal in a ``when`` condition."""
    if node.op in ("ref", "literal", "list"):
        return []
    if node.op in ("==", "!=", "in", "not in"):
        left, right = node.args
        if right.op == "ref":
            left, right = right, left
        match = _BRANCH_REF.fullmatch(str(left.args[0])) if left.op == "ref" else None
        if match is None:
            return []
        literals = right.args if right.op == "list" else (right,)
        return [
            (match.group(1), str(item.args[0]).strip())
            for item in literals
            if item.op == "literal" and isinstance(item.args[0], str | int | float)
            and not isinstance(item.args[0], bool)
        ]
    return [target for arg in node.args for target in branch_targets(arg)]
