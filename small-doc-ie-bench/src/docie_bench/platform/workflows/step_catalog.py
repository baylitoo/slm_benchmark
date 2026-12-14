"""What each workflow step kind does and which params it takes (served at
``GET /v1/workflows/steps``; the Builder generates its forms from it)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from docie_bench.platform.workflows.contracts import STEP_KINDS

ParamType = Literal["string", "text", "template", "integer", "boolean", "select", "string_list"]


class StepParam(BaseModel):
    name: str
    type: ParamType
    required: bool = False
    default: Any = None
    help: str = ""
    options: list[str] = Field(default_factory=list)


class StepKindInfo(BaseModel):
    kind: str
    label: str
    category: Literal["documents", "security", "inference", "integration"]
    description: str
    params: list[StepParam]


def _p(name: str, param_type: ParamType, help_text: str, **kw: Any) -> StepParam:
    return StepParam(name=name, type=param_type, help=help_text, **kw)


_INPUT = _p(
    "input",
    "template",
    "What this step reads, e.g. {{steps.parse.output}}.",
)

STEP_CATALOG: list[StepKindInfo] = [
    StepKindInfo(
        kind="parse",
        label="Parse document",
        category="documents",
        description="Turn a PDF or image into text, markdown and layout.",
        params=[
            _p(
                "strategy",
                "select",
                "auto uses embedded text and falls back to OCR per page.",
                default="auto",
                options=["auto", "text", "ocr", "vlm"],
            ),
            _p("document", "template", "Document to parse, e.g. {{input.document}}."),
        ],
    ),
    StepKindInfo(
        kind="chunk",
        label="Chunk text",
        category="documents",
        description="Split parsed text into retrieval-ready chunks.",
        params=[
            _p(
                "strategy",
                "select",
                "How chunk boundaries are chosen.",
                default="markdown",
                options=["fixed", "sentence", "markdown", "page"],
            ),
            _p("size", "integer", "Target chunk size in tokens.", default=512),
            _p("overlap", "integer", "Tokens shared between neighbouring chunks.", default=64),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="embed",
        label="Embed",
        category="documents",
        description="Turn chunks into vectors with an embedding deployment.",
        params=[
            _p("model", "string", "Embedding deployment name.", required=True),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="extract",
        label="Extract fields",
        category="documents",
        description="Fill a schema from the document with a structured extractor.",
        params=[
            _p("schema", "string", "Schema name, e.g. invoice.", required=True),
            _p("model", "string", "Extraction model profile or deployment.", required=True),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="pii_detect",
        label="Detect PII",
        category="security",
        description="Find personal data spans in text.",
        params=[
            _p(
                "entity_types",
                "string_list",
                "Entity types to look for. Empty means every supported type.",
                default=[],
            ),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="anonymize",
        label="Anonymize",
        category="security",
        description="Mask personal data before it goes further.",
        params=[
            _p(
                "operators",
                "select",
                "How detected values are replaced.",
                default="replace",
                options=["replace", "mask", "hash", "redact"],
            ),
            _p(
                "reversible",
                "boolean",
                "Keep a mapping so the output can be de-anonymized later.",
                default=False,
            ),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="guardrails",
        label="Guardrails",
        category="security",
        description="Check text for prompt injection and unsafe content; fails the run on a block.",
        params=[
            _p(
                "checks",
                "string_list",
                "Checks to run.",
                default=["prompt_injection", "jailbreak"],
            ),
            _INPUT,
        ],
    ),
    StepKindInfo(
        kind="chat",
        label="Chat completion",
        category="inference",
        description="Send a prompt to a chat deployment.",
        params=[
            _p("model", "string", "Chat deployment name.", required=True),
            _p(
                "prompt",
                "text",
                "Prompt template; may reference earlier steps.",
                required=True,
            ),
        ],
    ),
    StepKindInfo(
        kind="agent",
        label="Run agent",
        category="inference",
        description="Call a registered agent.",
        params=[
            _p("name", "string", "Agent name from the Agents registry.", required=True),
            _p("input", "text", "Message sent to the agent; may reference earlier steps."),
        ],
    ),
    StepKindInfo(
        kind="http",
        label="HTTP request",
        category="integration",
        description="Call an outbound webhook with the results so far.",
        params=[
            _p("url", "string", "Destination URL.", required=True),
            _p("method", "select", "HTTP method.", default="POST", options=["POST", "PUT", "GET"]),
            _p("body", "text", "Request body template (JSON)."),
        ],
    ),
]

STEPS_BY_KIND: dict[str, StepKindInfo] = {info.kind: info for info in STEP_CATALOG}
assert set(STEPS_BY_KIND) == set(STEP_KINDS), "step catalog out of sync with STEP_KINDS"
