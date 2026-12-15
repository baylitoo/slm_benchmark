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
        if _is_money(value):
            return {"amount": value["amount"], "currency": value["currency"]}
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value


_MONEY_KEYS = {"amount", "currency", "evidence_ids", "confidence"}


def _is_money(value: dict[str, Any]) -> bool:
    return (
        "amount" in value
        and "currency" in value
        and value.keys() <= _MONEY_KEYS
        and not isinstance(value["amount"], dict)
        and not isinstance(value["currency"], dict)
    )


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
    embedding: list[float] | str
    """Floats, or a base64 string when requested with ``encoding_format="base64"``."""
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
# Shapes still moving on the server: fields default, so a missing one is never fatal.


class ParseBlock(AdbiModel):
    id: str | None = None
    text: str = ""
    bbox: list[float] | None = None
    kind: str | None = None
    confidence: float | None = None


class ParsedPage(AdbiModel):
    page: int | None = None
    width: float | None = None
    height: float | None = None
    text: str | None = None
    markdown: str | None = None
    blocks: list[ParseBlock] = Field(default_factory=list)


class ParseResult(AdbiModel):
    strategy: str | None = None
    backend_version: str | None = None
    page_count: int | None = None
    pages: list[ParsedPage] = Field(default_factory=list)
    text: str | None = None
    markdown: str | None = None
    latency_ms: int | None = None
    cache_hit: bool | None = None
    quality: dict[str, Any] | None = None


class ParseStrategy(AdbiModel):
    id: str
    label: str | None = None
    description: str | None = None
    available: bool = True
    reason: str | None = None
    default: bool = False


class Chunk(AdbiModel):
    id: str | None = None
    text: str = ""
    start: int | None = None
    end: int | None = None
    page: int | None = None
    heading_path: list[str] | None = None
    tokens_estimate: int | None = None


class ChunkResult(AdbiModel):
    chunks: list[Chunk] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class EmbedItem(AdbiModel):
    id: str | None = None
    source: dict[str, Any] = Field(default_factory=dict)
    text: str | None = None
    vector: list[float] | None = None
    multi_vector: list[list[float]] | None = None
    norm: float | None = None


class DocumentEmbeddings(AdbiModel):
    model: str | None = None
    modality: str | None = None
    strategy: str | None = None
    dimensions: int | None = None
    items: list[EmbedItem] = Field(default_factory=list)
    latency_ms: int | None = None

    @property
    def vectors(self) -> list[list[float]]:
        return [item.vector for item in self.items if item.vector is not None]


# ---- AI Security ---------------------------------------------------------------


class PiiSpan(AdbiModel):
    type: str = ""
    start: int = 0
    end: int = 0
    text: str | None = None
    score: float | None = None
    analyzer: str | None = None


class PiiTextResult(AdbiModel):
    index: int = 0
    spans: list[PiiSpan] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class PiiDetection(AdbiModel):
    results: list[PiiTextResult] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    analyzers: list[str] = Field(default_factory=list)
    model: str | None = None
    latency_ms: float | None = None

    @property
    def spans(self) -> list[PiiSpan]:
        """Spans of every input text, in input order."""
        return [span for result in self.results for span in result.spans]


class AnonymizedItem(AdbiModel):
    type: str = ""
    start: int = 0
    end: int = 0
    operator: str | None = None
    replacement: str | None = None
    reversible: bool | None = None


class AnonymizeResult(AdbiModel):
    text: str = ""
    items: list[AnonymizedItem] = Field(default_factory=list)
    vault_token: str | None = None
    expires_at: float | None = None


class DeanonymizeResult(AdbiModel):
    text: str = ""
    restored: int | None = None


class GuardrailCheck(AdbiModel):
    check: str = ""
    verdict: str = "allow"
    score: float | None = None
    reasons: list[str] = Field(default_factory=list)
    layers: list[str] = Field(default_factory=list)


class GuardrailVerdict(AdbiModel):
    verdict: str = "allow"
    checks: list[GuardrailCheck] = Field(default_factory=list)
    latency_ms: float | None = None
    model: dict[str, Any] | None = None

    @property
    def blocked(self) -> bool:
        return self.verdict == "block"


class AuditEvent(AdbiModel):
    id: int | str | None = None
    created_at: str | None = None
    api_key_id: str | None = None
    action: str | None = None
    verdict: str | None = None
    entity_counts: dict[str, int] = Field(default_factory=dict)
    latency_ms: int | None = None
    request_id: str | None = None


class AuditPage(AdbiModel):
    events: list[AuditEvent] = Field(default_factory=list)
    next_cursor: int | None = None
    total: int | None = None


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
    enabled: bool | None = None
    version: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class StepResult(AdbiModel):
    id: str = ""
    status: str = "queued"
    output: Any = None
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RunStarted(AdbiModel):
    run_id: str
    status: str = "queued"
    mode: str | None = None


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
    name: str | None = None
    workflow: str | None = None
    cron: str | None = None
    timezone: str = "UTC"
    description: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    next_fire_at: str | None = None
    last_fired_at: str | None = None
    last_run_id: str | None = None
    last_error: str | None = None


class SchedulePreview(AdbiModel):
    cron: str | None = None
    timezone: str | None = None
    description: str | None = None
    next_fire_times: list[str] = Field(default_factory=list)


class ScheduleTriggered(AdbiModel):
    schedule_id: str | None = None
    event_ids: list[str] = Field(default_factory=list)
