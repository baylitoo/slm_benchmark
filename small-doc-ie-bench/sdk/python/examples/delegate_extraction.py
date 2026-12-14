"""A frontier agent delegates document extraction to the ADBI platform.

The agent (any tool-calling LLM) never sees the raw document. It calls
``extract_claim`` as a tool; the platform runs a small in-house model on the
document, and the agent receives structured fields plus a validity flag.
Personal data in free-text fields is pseudonymized before it leaves.

    export ADBI_BASE_URL=https://adbi.example.com
    export ADBI_API_KEY=sk-...
    python delegate_extraction.py claim.pdf
"""

from __future__ import annotations

import json
import sys
from typing import Any

from adbi_platform import Client, DynamicField, DynamicSchema, ModelLoadingError

CLAIM_SCHEMA = DynamicSchema(
    document_type="claim_form",
    fields=[
        DynamicField(name="policy_number", type="string", description="Insurance policy id"),
        DynamicField(name="incident_date", type="date"),
        DynamicField(name="claimed_amount", type="money"),
        DynamicField(name="incident_description", type="string"),
    ],
)

# Tool definition handed to the frontier agent (OpenAI / Anthropic tool format alike).
EXTRACT_CLAIM_TOOL = {
    "name": "extract_claim",
    "description": "Extract policy number, incident date, amount and description "
    "from an insurance claim document. Returns structured JSON.",
    "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Path of the claim PDF"}},
        "required": ["path"],
    },
}

client = Client(timeout=300)


def setup() -> None:
    """Save the schema once; re-running updates it in place."""
    client.schemas.save(CLAIM_SCHEMA, overwrite=True)


def extract_claim(path: str) -> dict[str, Any]:
    """The tool body the agent's runtime executes."""
    try:
        extraction = client.extract.stream_result(
            path, deployment="nuextract3", dynamic_schema_name="claim_form"
        )
    except ModelLoadingError as exc:
        return {"status": "retry", "retry_after_seconds": exc.eta_seconds}
    fields = extraction.flatten()
    description = fields.get("incident_description")
    if isinstance(description, str) and description:
        fields["incident_description"] = client.security.anonymize(
            description, operator="pseudonymize"
        ).text
    return {
        "status": "ok",
        "fields": fields,
        "valid": extraction.validation.valid,
        "warnings": extraction.validation.warnings,
    }


if __name__ == "__main__":
    setup()
    print(json.dumps(extract_claim(sys.argv[1]), indent=2, default=str))
