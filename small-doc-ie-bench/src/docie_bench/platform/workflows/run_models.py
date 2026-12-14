"""Run shapes the executor, the store and the runs API share.

They widen the contract models: a step can be ``skipped`` (with a ``reason``)
and a run records whether it was a ``dry_run``.
"""

from __future__ import annotations

from docie_bench.platform.workflows.contracts import RunRecord, StepResult

SKIPPED = "skipped"


class StepOutcome(StepResult):
    # RunStatus plus "skipped".
    status: str  # type: ignore[assignment]
    # Why a skipped step did not run.
    reason: str | None = None


class WorkflowRun(RunRecord):
    steps: list[StepOutcome] = []  # type: ignore[assignment]
    dry_run: bool = False
