"""Evaluation suites for the platform products: PII, anonymization, guardrails, parse.

Run with ``python -m docie_bench.platform.evals``; see ``docs/platform/evals.md``.
"""

from docie_bench.platform.evals.runner import SUITES, run, to_markdown
from docie_bench.platform.evals.targets import (
    CallableTarget,
    EvalTargetError,
    HttpTarget,
    InProcessTarget,
    TargetUnavailableError,
)

__all__ = [
    "SUITES",
    "CallableTarget",
    "EvalTargetError",
    "HttpTarget",
    "InProcessTarget",
    "TargetUnavailableError",
    "run",
    "to_markdown",
]
