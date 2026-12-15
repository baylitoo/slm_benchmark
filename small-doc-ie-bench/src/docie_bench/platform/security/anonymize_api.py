"""POST /v1/security/anonymize and /deanonymize: reversible masking."""

from __future__ import annotations

import time
from collections import Counter
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from docie_bench.platform.security import detection, vault
from docie_bench.platform.security.anonymization import (
    OPERATORS,
    REVERSIBLE_OPERATORS,
    SUPPORTED_ENTITY_TYPES,
    OperatorConfig,
    OperatorName,
    anonymize_text,
    restore,
    salt_configured,
    service_detector,
)
from docie_bench.platform.security.audit_store import AuditDependency
from docie_bench.security import TenantDependency
from docie_bench.studio.key_crypto import KeyEncryptionUnavailableError, encryption_configured

router = APIRouter(prefix="/v1/security", tags=["AI Security"])

_MAX_TEXT = 200_000
# Replacements can outgrow short values (a 64-char hash for "a@b.fr"), so restore
# accepts the worst-case expansion of an accepted input.
_MAX_RESTORE_TEXT = 10 * _MAX_TEXT


Analyzer = Literal["regex", "model"]


def _default_analyzers() -> list[Analyzer]:
    return ["regex"]


class AnonymizeRequest(BaseModel):
    text: str = Field(max_length=_MAX_TEXT)
    entity_types: list[str] | None = None
    operators: dict[str, OperatorConfig] = Field(default_factory=dict)
    default_operator: OperatorConfig = Field(default_factory=OperatorConfig)
    reversible: bool = False
    ttl_seconds: int = Field(
        default=vault.DEFAULT_TTL_SECONDS, ge=vault.MIN_TTL_SECONDS, le=vault.MAX_TTL_SECONDS
    )
    analyzers: list[Analyzer] = Field(default_factory=_default_analyzers, min_length=1)
    model: str | None = Field(
        default=None, description="Deployed encoder for the 'model' analyzer."
    )
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _model_named(self) -> AnonymizeRequest:
        if "model" in self.analyzers and not self.model:
            raise ValueError("the 'model' analyzer needs 'model' (a deployed encoder)")
        return self

    @field_validator("default_operator", mode="before")
    @classmethod
    def _operator_shorthand(cls, value: object) -> object:
        return {"op": value} if isinstance(value, str) else value


class AnonymizedItemView(BaseModel):
    type: str
    start: int
    end: int
    operator: OperatorName
    replacement: str
    reversible: bool


class AnonymizeResponse(BaseModel):
    text: str
    items: list[AnonymizedItemView]
    vault_token: str | None = None
    expires_at: float | None = None


class DeanonymizeRequest(BaseModel):
    text: str = Field(max_length=_MAX_RESTORE_TEXT)
    vault_token: str = Field(min_length=1, max_length=64)


class DeanonymizeResponse(BaseModel):
    text: str
    restored: int


class AnonymizeOptions(BaseModel):
    entity_types: list[str]
    operators: list[str]
    reversible_operators: list[str]
    reversible_available: bool
    hash_salt_configured: bool
    min_ttl_seconds: int = vault.MIN_TTL_SECONDS
    max_ttl_seconds: int = vault.MAX_TTL_SECONDS


@router.get("/anonymize/options", response_model=AnonymizeOptions)
def anonymize_options() -> AnonymizeOptions:
    return AnonymizeOptions(
        entity_types=list(SUPPORTED_ENTITY_TYPES),
        operators=list(OPERATORS),
        reversible_operators=sorted(REVERSIBLE_OPERATORS),
        reversible_available=encryption_configured(),
        hash_salt_configured=salt_configured(),
    )


@router.post("/anonymize", response_model=AnonymizeResponse)
def anonymize(
    body: AnonymizeRequest, tenant: TenantDependency, audit: AuditDependency
) -> AnonymizeResponse:
    started = time.perf_counter()
    with audit.failing("anonymize", input_chars=len(body.text)):
        response = _anonymize(body, tenant.tenant_id)
    audit(
        "anonymize",
        "masked" if response.items else "allowed",
        entity_counts=dict(Counter(item.type for item in response.items)),
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=len(body.text),
    )
    return response


def _anonymize(body: AnonymizeRequest, tenant_id: str) -> AnonymizeResponse:
    if body.reversible and not encryption_configured():
        raise HTTPException(
            status_code=503,
            detail="reversible anonymization needs API_KEY_ENCRYPTION_KEY to seal the vault",
        )
    try:
        guard = detection.resolve_guard(body.model) if body.model else None
        result = anonymize_text(
            body.text,
            tenant_id=tenant_id,
            entity_types=body.entity_types,
            operators=body.operators,
            default_operator=body.default_operator,
            detector=service_detector(
                analyzers=body.analyzers, guard_model=guard, min_score=body.min_score
            ),
        )
    except detection.DetectionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    if len(result.text) > _MAX_RESTORE_TEXT:
        raise HTTPException(status_code=422, detail="anonymized text exceeds the restore limit")
    token: str | None = None
    expires_at: float | None = None
    if body.reversible:
        try:
            token, expires_at = vault.store_mapping(
                result.mapping, tenant_id=tenant_id, ttl_seconds=body.ttl_seconds
            )
        except KeyEncryptionUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AnonymizeResponse(
        text=result.text,
        items=[AnonymizedItemView(**vars(item)) for item in result.items],
        vault_token=token,
        expires_at=expires_at,
    )


@router.post("/deanonymize", response_model=DeanonymizeResponse)
def deanonymize(
    body: DeanonymizeRequest, tenant: TenantDependency, audit: AuditDependency
) -> DeanonymizeResponse:
    started = time.perf_counter()
    with audit.failing("deanonymize", input_chars=len(body.text)):
        try:
            mapping = vault.load_mapping(body.vault_token, tenant_id=tenant.tenant_id)
        except KeyEncryptionUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if mapping is None:
            raise HTTPException(
                status_code=404,
                detail="vault token not found or expired",
                headers={"X-Docie-Error": "not_found"},
            )
        text, restored = restore(body.text, mapping)
    audit(
        "deanonymize",
        "allowed",
        entity_counts={"RESTORED": restored},
        latency_ms=(time.perf_counter() - started) * 1000,
        input_chars=len(body.text),
    )
    return DeanonymizeResponse(text=text, restored=restored)
