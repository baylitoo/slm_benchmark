"""Shared workflow contracts: the definitions API, the executor and the
scheduler all speak these shapes, so they can be built independently.

A workflow is an ordered list of steps; each step names a ``kind`` (one of
``STEP_KINDS``) and its ``params``. A step's output is available to later
steps as ``{{steps.<id>.output}}`` inside string params. Runs are started by
sending ``RUN_REQUESTED_EVENT`` with a ``RunRequest`` payload (the scheduler
and ``POST /v1/workflows/{name}/runs`` both do exactly that).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

RUN_REQUESTED_EVENT = "workflows/run.requested"

STEP_KINDS = (
    "parse",  # POST /v1/documents/parse
    "chunk",  # POST /v1/documents/chunk
    "embed",  # POST /v1/documents/embed
    "extract",  # structured extraction (/v1/studio/extract semantics)
    "pii_detect",  # POST /v1/security/pii/detect
    "anonymize",  # POST /v1/security/anonymize
    "guardrails",  # POST /v1/security/guardrails/check
    "transcribe",  # /v1/audio/transcriptions on a speech deployment
    "chat",  # /v1/chat/completions on a deployment
    "agent",  # /v1/agents/{name}
    "http",  # outbound webhook
    "deliver",  # send results through a saved connector (webhook, S3, email)
    "condition",  # pick the first branch whose expression holds
    "delay",  # wait before the steps that follow
)
StepKind = Literal[
    "parse",
    "chunk",
    "embed",
    "extract",
    "pii_detect",
    "anonymize",
    "guardrails",
    "transcribe",
    "chat",
    "agent",
    "http",
    "deliver",
    "condition",
    "delay",
]


class StepSpec(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    kind: StepKind
    params: dict[str, Any] = Field(default_factory=dict)
    # Steps that must finish first. None keeps the historical meaning: the
    # step runs after the one listed before it. An empty list is a root.
    needs: list[str] | None = None
    # Skip the step unless this template renders truthy, e.g.
    # "{{steps.check.output.verdict}} == allow".
    when: str | None = None


class WorkflowSpec(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")
    description: str = ""
    steps: list[StepSpec] = Field(min_length=1)
    # Canvas state owned by the Builder (node positions, viewport, notes).
    # Opaque to the executor.
    layout: dict[str, Any] | None = None


class RunRequest(BaseModel):
    workflow: str
    input: dict[str, Any] = Field(default_factory=dict)
    trigger: Literal["manual", "schedule", "api"] = "manual"
    schedule_id: str | None = None
    # Steps that write outside the platform are simulated, never executed.
    dry_run: bool = False


RunStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "skipped"]


class StepResult(BaseModel):
    id: str
    status: RunStatus
    output: Any = None
    error: str | None = None
    # Why a step was skipped or simulated.
    reason: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RunRecord(BaseModel):
    id: str
    workflow: str
    status: RunStatus
    trigger: str
    input: dict[str, Any] = Field(default_factory=dict)
    steps: list[StepResult] = Field(default_factory=list)
    dry_run: bool = False
    created_at: datetime
    finished_at: datetime | None = None
