"""Typed response models. All accept unknown fields, so newer servers never break older clients."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AdbiModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ---- Extraction ----------------------------------------------------------------


class ExtractionValidation(AdbiModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Usage(AdbiModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ExtractionResult(AdbiModel):
    request_id: str
    schema_name: str
    model_profile: str
    document_hash: str | None = None
    result: dict[str, Any]
    validation: ExtractionValidation
    usage: Usage | None = None
    latency_ms: int
    dynamic_schema: dict[str, Any] | None = None
    routing: dict[str, Any] | None = None
    response_format_style: str | None = None
    queue_wait_ms: int | None = None
    served_by: dict[str, Any] | None = None

    def flatten(self) -> dict[str, Any]:
        """``result`` with each ``{"value": ..., "confidence": ...}`` field unwrapped."""
        return {k: _unwrap(v) for k, v in self.result.items()}


def _unwrap(value: Any) -> Any:
    if isinstance(value, dict):
        if "value" in value and "confidence" in value:
            return value["value"]
        if "amount" in value and "currency" in value:
            return {"amount": value["amount"], "currency": value["currency"]}
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value


class ExtractStreamEvent(AdbiModel):
    """One ``/v1/extract/stream`` frame: ``phase``, ``delta``, ``reset`` or ``result``.

    ``delta`` text is a raw live preview; only the ``result`` event is the answer.
    """

    type: str
    phase: str | None = None
    text: str | None = None
    result: ExtractionResult | None = None


class StudioTrigger(AdbiModel):
    event_ids: list[str]
    channel: str | None = None
    topics: list[str] = Field(default_factory=list)


class StudioRun(AdbiModel):
    run_id: str | None = None
    status: str | None = None
    output: Any = None
    error: Any = None


DynamicFieldType = Literal["string", "date", "number", "money", "object", "list"]


class DynamicField(AdbiModel):
    name: str
    type: DynamicFieldType
    description: str | None = None
    fields: list[DynamicField] = Field(default_factory=list)


class DynamicSchema(AdbiModel):
    """A runtime extraction schema; saved under its ``document_type``."""

    document_type: str
    fields: list[DynamicField]


class SavedSchema(AdbiModel):
    name: str | None = None
    spec: dict[str, Any] | None = None


# ---- Inference -----------------------------------------------------------------


class ChatMessage(AdbiModel):
    role: str
    content: Any = None


class ChatChoice(AdbiModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None


class ChatCompletion(AdbiModel):
    id: str | None = None
    object: str | None = None
    created: int | None = None
    model: str | None = None
    choices: list[ChatChoice] = Field(default_factory=list)
    usage: Usage | None = None


class ChatCompletionChunk(AdbiModel):
    id: str | None = None
    object: str | None = None
    model: str | None = None
    choices: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def delta_text(self) -> str:
        parts = []
        for choice in self.choices:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                parts.append(delta["content"])
        return "".join(parts)


class Embedding(AdbiModel):
    index: int = 0
    embedding: list[float]
    object: str | None = None


class EmbeddingResponse(AdbiModel):
    data: list[Embedding] = Field(default_factory=list)
    model: str | None = None
    usage: Usage | None = None


class RerankResult(AdbiModel):
    index: int
    relevance_score: float
    document: Any = None


class RerankResponse(AdbiModel):
    results: list[RerankResult] = Field(default_factory=list)
    model: str | None = None


# ---- Document Intelligence -----------------------------------------------------


class ParsedPage(AdbiModel):
    page: int | None = None
    text: str = ""
    markdown: str | None = None
    blocks: list[dict[str, Any]] = Field(default_factory=list)


class ParseResult(AdbiModel):
    strategy: str | None = None
    text: str = ""
    markdown: str | None = None
    pages: list[ParsedPage] = Field(default_factory=list)


class Chunk(AdbiModel):
    text: str
    index: int
    start: int | None = None
    end: int | None = None
    section_path: list[str] = Field(default_factory=list)
    page: int | None = None


class ChunkResult(AdbiModel):
    chunks: list[Chunk] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class DocumentEmbeddings(AdbiModel):
    model: str | None = None
    dimensions: int | None = None
    data: list[Embedding] = Field(default_factory=list)


# ---- AI Security ---------------------------------------------------------------


class PiiEntity(AdbiModel):
    type: str
    start: int
    end: int
    value: str | None = None
    score: float | None = None
    source: str | None = None


class PiiDetection(AdbiModel):
    entities: list[PiiEntity] = Field(default_factory=list)


class AnonymizeResult(AdbiModel):
    text: str
    token: str | None = None
    entities: list[PiiEntity] = Field(default_factory=list)


class DeanonymizeResult(AdbiModel):
    text: str


class GuardrailCheck(AdbiModel):
    name: str | None = None
    flagged: bool | None = None
    score: float | None = None


class GuardrailVerdict(AdbiModel):
    flagged: bool | None = None
    verdict: str | None = None
    score: float | None = None
    checks: list[GuardrailCheck] = Field(default_factory=list)


class AuditEntry(AdbiModel):
    id: str | int | None = None
    action: str | None = None
    created_at: datetime | None = None


# ---- Workflows -----------------------------------------------------------------

StepKind = Literal[
    "parse",
    "chunk",
    "embed",
    "extract",
    "pii_detect",
    "anonymize",
    "guardrails",
    "chat",
    "agent",
    "http",
]
RunStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})


class WorkflowStep(AdbiModel):
    id: str
    kind: StepKind
    params: dict[str, Any] = Field(default_factory=dict)


class Workflow(AdbiModel):
    name: str
    description: str = ""
    steps: list[WorkflowStep] = Field(default_factory=list)
    version: int | None = None
    enabled: bool | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class StepResult(AdbiModel):
    id: str
    status: str
    output: Any = None
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class WorkflowRun(AdbiModel):
    id: str
    workflow: str | None = None
    status: str = "queued"
    trigger: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    steps: list[StepResult] = Field(default_factory=list)
    created_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES


class Schedule(AdbiModel):
    id: str
    workflow: str
    cron: str
    timezone: str = "UTC"
    input: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    next_run_at: datetime | None = None
