"""A workflow's dependency graph, checked before a run starts.

``needs`` lists the steps a step waits for. ``None`` keeps the historical
meaning (after the step listed before it), ``[]`` is a root.
"""

from __future__ import annotations

from docie_bench.platform.workflows.contracts import WorkflowSpec


class GraphError(ValueError):
    """The steps cannot be ordered: unknown or duplicate id, or a cycle."""


def _cycle(needs: dict[str, list[str]], blocked: set[str]) -> list[str]:
    """One dependency cycle among ``blocked``, closed on its first step."""
    path: list[str] = []
    current = min(blocked)
    while current not in path:
        path.append(current)
        current = next(n for n in needs[current] if n in blocked)
    return [*path[path.index(current) :], current]


def dependency_map(spec: WorkflowSpec) -> dict[str, list[str]]:
    """Each step's dependencies, implicit ones made explicit, in listed order.

    Raises ``GraphError`` on a duplicate id, a dependency that is not a step
    of the workflow, a step that needs itself, or a cycle.
    """
    needs: dict[str, list[str]] = {}
    previous: str | None = None
    for step in spec.steps:
        if step.id in needs:
            raise GraphError(f"duplicate step id '{step.id}'")
        if step.needs is None:
            needs[step.id] = [previous] if previous is not None else []
        else:
            needs[step.id] = list(dict.fromkeys(step.needs))
        previous = step.id
    for step_id, deps in needs.items():
        for dep in deps:
            if dep == step_id:
                raise GraphError(f"step '{step_id}' cannot need itself")
            if dep not in needs:
                raise GraphError(f"step '{step_id}' needs '{dep}', which is not a step")
    placed: set[str] = set()
    while len(placed) < len(needs):
        ready = [s for s, deps in needs.items() if s not in placed and set(deps) <= placed]
        if not ready:
            blocked = set(needs) - placed
            loop = " needs ".join(_cycle(needs, blocked))
            raise GraphError(f"dependency cycle: {loop}")
        placed.update(ready)
    return needs
