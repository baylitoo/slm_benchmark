"""Recommended small security models for the guardrails classifier layer.

Static catalog shown in the Guardrails page; none ship pre-deployed
(``deployments`` is filled per request with the live deployments serving a
model). ``serving``
says how the encoder shim reaches each one: ``gliner2_tasks`` runs today
(moderation ``tasks`` on a GLiNER2 guardrails checkpoint), ``gliner_entities``
feeds the PII check, ``sequence_classifier`` needs a text-classification backend
returning ``classification: [{label, score}]``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Serving = Literal["gliner2_tasks", "gliner_entities", "sequence_classifier"]


class GuardrailModel(BaseModel):
    name: str
    hf_repo: str
    task: str
    checks: list[str]
    params: str
    license: str
    languages: list[str]
    serving: Serving
    gated: bool = False
    status: Literal["recommended", "deployed"] = "recommended"
    deployments: list[str] = []
    note: str


GUARDRAIL_MODELS: list[GuardrailModel] = [
    GuardrailModel(
        name="Llama Prompt Guard 2 (22M)",
        hf_repo="meta-llama/Llama-Prompt-Guard-2-22M",
        task="text-classification",
        checks=["prompt_injection", "jailbreak"],
        params="22M backbone (71M with embeddings)",
        license="Llama 4 Community License",
        languages=["en", "fr", "de", "es", "it", "pt", "hi", "th"],
        serving="sequence_classifier",
        gated=True,
        note="CPU-friendly injection/jailbreak classifier; benign vs malicious.",
    ),
    GuardrailModel(
        name="Llama Prompt Guard 2 (86M)",
        hf_repo="meta-llama/Llama-Prompt-Guard-2-86M",
        task="text-classification",
        checks=["prompt_injection", "jailbreak"],
        params="86M backbone (279M with embeddings)",
        license="Llama 4 Community License",
        languages=["en", "fr", "de", "es", "it", "pt", "hi", "th"],
        serving="sequence_classifier",
        gated=True,
        note="Higher-recall multilingual variant (mDeBERTa).",
    ),
    GuardrailModel(
        name="ProtectAI DeBERTa v3 prompt injection v2",
        hf_repo="protectai/deberta-v3-base-prompt-injection-v2",
        task="text-classification",
        checks=["prompt_injection"],
        params="184M",
        license="Apache-2.0",
        languages=["en"],
        serving="sequence_classifier",
        note="SAFE / INJECTION labels; English only.",
    ),
    GuardrailModel(
        name="GLiNER2 Guardrails PII Multi",
        hf_repo="fastino/GLiNER2-Guardrails-PII-Multi",
        task="token-classification + moderation",
        checks=["prompt_injection", "jailbreak", "pii_leak"],
        params="307M",
        license="Apache-2.0",
        languages=["en", "fr", "es", "de", "it", "pt", "nl"],
        serving="gliner2_tasks",
        note="One checkpoint for jailbreak_detection, prompt_safety and PII spans.",
    ),
    GuardrailModel(
        name="GLiNER multi PII v1",
        hf_repo="urchade/gliner_multi_pii-v1",
        task="token-classification",
        checks=["pii_leak"],
        params="~290M",
        license="Apache-2.0",
        languages=["en", "fr", "de", "es", "pt", "it"],
        serving="gliner_entities",
        note="Zero-shot PII entities; the encoder shim's default model.",
    ),
]
