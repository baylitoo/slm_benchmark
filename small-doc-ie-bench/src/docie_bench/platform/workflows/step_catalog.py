"""What each workflow step kind does, which params it takes and what it
returns (served at ``GET /v1/workflows/steps``; the Builder generates its
palette, forms and variable picker from it)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from docie_bench.platform.workflows.contracts import STEP_KINDS

ParamType = Literal[
    "string",
    "text",
    "template",
    "integer",
    "boolean",
    "select",
    "string_list",
    "branches",  # [{"name": ..., "when": <condition>}], see logic_steps
    "duration",  # "30s", "15m", "2h", "3d"
]
# Which list the Builder offers for a string param (free text stays allowed).
ParamPicker = Literal["model", "speech_model", "schema", "agent", "connector"]

# Languages Cohere Transcribe 2 lists; "auto" lets the model detect it.
TRANSCRIBE_LANGUAGES = [
    "auto", "en", "fr", "nl", "de", "es", "it", "pt", "pl", "el", "ar", "ja", "ko", "vi", "zh",
]
PaletteGroup = Literal["documents", "security", "models", "output", "logic"]
# Hue of the step's icon on the canvas.
Tone = Literal["orange", "violet", "blue", "teal", "rose", "amber"]
GROUP_TONES: dict[str, Tone] = {
    "documents": "blue",
    "security": "amber",
    "models": "teal",
    "output": "rose",
    "logic": "violet",
}


class StepParam(BaseModel):
    name: str
    type: ParamType
    required: bool = False
    default: Any = None
    help: str = ""
    options: list[str] = Field(default_factory=list)
    picker: ParamPicker | None = None


class StepOutput(BaseModel):
    """One field of a step's output, reachable as ``{{steps.<id>.output.<path>}}``."""

    path: str
    type: Literal["string", "number", "boolean", "object", "array"]
    description: str = ""


class StepKindInfo(BaseModel):
    kind: str
    label: str
    category: Literal["documents", "security", "inference", "integration", "logic"]
    description: str
    params: list[StepParam]
    group: PaletteGroup = "documents"
    # Defaults to the group's tone.
    tone: Tone | None = None
    outputs: list[StepOutput] = Field(default_factory=list)
    # The step sends data outside the platform (or may, for an agent with tools).
    writes_external: bool = False


def _o(path: str, output_type: str, description: str) -> StepOutput:
    return StepOutput(path=path, type=output_type, description=description)  # type: ignore[arg-type]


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
        group="documents",
        outputs=[
            _o("text", "string", "Plain text of the whole document."),
            _o("markdown", "string", "The document as markdown."),
            _o("pages", "array", "One entry per page."),
            _o("page_count", "number", "Number of pages."),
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
        group="documents",
        outputs=[
            _o("chunks", "array", "The chunks, in reading order."),
            _o("count", "number", "Number of chunks."),
            _o("stats", "object", "Size statistics."),
        ],
    ),
    StepKindInfo(
        kind="embed",
        label="Embed",
        category="documents",
        description="Turn chunks into vectors with an embedding deployment.",
        params=[
            _p("model", "string", "Embedding deployment name.", required=True, picker="model"),
            _INPUT,
        ],
        group="documents",
        outputs=[
            _o("items", "array", "One vector per input."),
            _o("count", "number", "Number of vectors."),
            _o("dimensions", "number", "Vector size."),
            _o("model", "string", "Deployment that produced the vectors."),
        ],
    ),
    StepKindInfo(
        kind="extract",
        label="Extract fields",
        category="documents",
        description="Fill a schema from the document with a structured extractor.",
        params=[
            _p("schema", "string", "Schema name, e.g. invoice.", required=True, picker="schema"),
            _p(
                "model",
                "string",
                "Extraction model profile or deployment.",
                required=True,
                picker="model",
            ),
            _INPUT,
        ],
        group="documents",
        outputs=[
            _o("data", "object", "The extracted fields."),
            _o("schema_name", "string", "Schema that was filled."),
            _o("validation", "object", "Schema validation result."),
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
        group="security",
        outputs=[
            _o("spans", "array", "Detected personal data spans."),
            _o("counts", "object", "Number of spans per entity type."),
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
        group="security",
        outputs=[
            _o("text", "string", "The anonymized text."),
            _o("items", "array", "What was replaced."),
            _o("vault_token", "string", "Token to de-anonymize later (reversible only)."),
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
        group="security",
        outputs=[
            _o("verdict", "string", "allow, or flag; a block fails the step."),
            _o("checks", "array", "The result of each check."),
        ],
    ),
    StepKindInfo(
        kind="transcribe",
        label="Transcribe audio",
        category="inference",
        description="Turn speech in an audio file into text with a speech-to-text deployment.",
        params=[
            _p(
                "model",
                "string",
                "Speech-to-text deployment name.",
                required=True,
                picker="speech_model",
            ),
            _p(
                "audio",
                "template",
                "Audio file to transcribe (WAV, MP3, FLAC, M4A, Ogg, WebM), "
                "e.g. {{input.document}}.",
                required=True,
            ),
            _p(
                "language",
                "select",
                "Set it when known; detection on short clips can guess wrong.",
                default="auto",
                options=TRANSCRIBE_LANGUAGES,
            ),
        ],
        group="models",
        outputs=[
            _o("text", "string", "The transcript."),
            _o("language", "string", "The language asked for, or auto."),
            _o("filename", "string", "Name of the audio file."),
            _o("usage", "object", "Token usage."),
        ],
    ),
    StepKindInfo(
        kind="chat",
        label="Chat completion",
        category="inference",
        description="Send a prompt to a chat deployment.",
        params=[
            _p("model", "string", "Chat deployment name.", required=True, picker="model"),
            _p(
                "prompt",
                "text",
                "Prompt template; may reference earlier steps.",
                required=True,
            ),
        ],
        group="models",
        outputs=[
            _o("text", "string", "The model's answer."),
            _o("usage", "object", "Token usage."),
        ],
    ),
    StepKindInfo(
        kind="agent",
        label="Run agent",
        category="inference",
        description="Call a registered agent.",
        params=[
            _p(
                "name",
                "string",
                "Agent name from the Agents registry.",
                required=True,
                picker="agent",
            ),
            _p("input", "text", "Message sent to the agent; may reference earlier steps."),
        ],
        group="models",
        outputs=[
            _o("text", "string", "The agent's answer."),
            _o("usage", "object", "Token usage."),
        ],
        writes_external=True,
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
        group="output",
        outputs=[
            _o("status_code", "number", "HTTP status of the response."),
            _o("body", "object", "Response body (JSON when it parses, else text)."),
        ],
        writes_external=True,
    ),
    StepKindInfo(
        kind="deliver",
        label="Deliver",
        category="integration",
        description="Send results through a saved connector: webhook, S3 bucket or email.",
        params=[
            _p("connector", "string", "Connector name.", required=True, picker="connector"),
            _p("payload", "template", "What to send, usually an earlier step's output."),
        ],
        group="output",
        outputs=[
            _o("status", "string", "succeeded when the connector accepted the delivery."),
            _o("delivery_id", "string", "Id of the entry in the connector's delivery log."),
        ],
        writes_external=True,
    ),
    StepKindInfo(
        kind="condition",
        label="Condition",
        category="logic",
        description="Send the run down the first branch whose expression holds.",
        params=[
            _p(
                "branches",
                "branches",
                "Tried in order; the first expression that holds wins.",
                required=True,
                default=[{"name": "yes", "when": ""}],
            ),
            _p(
                "default",
                "string",
                "Name of the branch taken when no expression holds.",
                default="else",
            ),
        ],
        group="logic",
        outputs=[_o("branch", "string", "Name of the branch that was taken.")],
    ),
    StepKindInfo(
        kind="delay",
        label="Delay",
        category="logic",
        description="Wait before the steps that follow.",
        params=[
            _p(
                "duration",
                "duration",
                "How long to wait: 30s, 15m, 2h or 3d.",
                required=True,
                default="1h",
            ),
        ],
        group="logic",
        tone="amber",
        outputs=[
            _o("duration", "string", "The wait, as written."),
            _o("seconds", "number", "The wait in seconds."),
        ],
    ),
]
for _info in STEP_CATALOG:
    _info.tone = _info.tone or GROUP_TONES[_info.group]

STEPS_BY_KIND: dict[str, StepKindInfo] = {info.kind: info for info in STEP_CATALOG}
assert set(STEPS_BY_KIND) == set(STEP_KINDS), "step catalog out of sync with STEP_KINDS"
