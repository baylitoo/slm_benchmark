"""POST /v1/documents/summarize, /translate, /compare."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents import compare as compare_engine
from docie_bench.platform.documents import transform as engine
from docie_bench.platform.documents.transform import Chat, ChatReply, TransformError
from docie_bench.security import TenantContext, tenant_guard

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# Starlette caps a non-file multipart field at 1 MB; larger pastes go as a file part.
MAX_TEXT_CHARS = 1_000_000
USAGE_SURFACE = "documents"

# Same dependency the platform router is mounted behind: FastAPI caches it per
# request, so this hands the route that TenantContext without a second acquire.
TenantParam = Annotated[TenantContext, Depends(tenant_guard)]


class UpstreamError(Exception):
    def __init__(self, response: JSONResponse) -> None:
        super().__init__("upstream failed")
        self.response = response


class ServedModel(BaseModel):
    model: str
    served_model: str
    served_by: str | None = None
    context_length: int | None = None


class SummarizeResponse(BaseModel):
    summary: str
    key_facts: dict[str, Any] | None = None
    style: str
    length: str
    language: str
    input_chars: int
    chunks: int
    calls: int
    latency_ms: int
    model: ServedModel
    warnings: list[str] = []


class GlossaryItem(BaseModel):
    term: str
    source_count: int
    output_count: int
    preserved: bool


class TranslateResponse(BaseModel):
    translation: str
    source_language: str
    target_language: str
    input_chars: int
    chunks: int
    calls: int
    glossary: list[GlossaryItem]
    latency_ms: int
    model: ServedModel
    warnings: list[str] = []


class UnitView(BaseModel):
    text: str
    start: int
    end: int


class InlineView(BaseModel):
    text: str
    op: str


class DiffRowView(BaseModel):
    id: str
    op: str
    left: UnitView | None = None
    right: UnitView | None = None
    left_index: int | None = None
    right_index: int | None = None
    inline_left: list[InlineView] = []
    inline_right: list[InlineView] = []


class ChangeView(BaseModel):
    category: str
    description: str
    hunks: list[str]
    before: str | None = None
    after: str | None = None


class CompareStats(BaseModel):
    added: int
    removed: int
    changed: int
    unchanged: int
    similarity: float


class CompareResponse(BaseModel):
    granularity: str
    stats: CompareStats
    rows: list[DiffRowView]
    changes: list[ChangeView] | None = None
    latency_ms: int
    model: ServedModel | None = None
    warnings: list[str] = []


# -- seams (monkeypatched in tests) ------------------------------------------


async def resolve_model(model: str) -> ModelProfile | JSONResponse:
    from docie_bench.chat_api import _resolve_or_error

    return await _resolve_or_error(model)


def context_length_for(profile: ModelProfile) -> int | None:
    from docie_bench.chat_api import _context_length_for_profile

    found = _context_length_for_profile(profile)
    if found is None and profile.served_by_deployment:
        found = _context_length_for_profile(
            dataclasses.replace(profile, name=profile.served_by_deployment)
        )
    return found


def chat_for(profile: ModelProfile, tenant: TenantContext) -> Chat:
    """One non-streaming completion per call through the shared chat upstream."""
    from docie_bench.agents.api import _client
    from docie_bench.chat_api import _post_upstream, _record_usage_outcome
    from docie_bench.llm.mojibake import fix_completion_content
    from docie_bench.serving import recency
    from docie_bench.settings import get_settings

    url = f"{profile.base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"}

    async def chat(messages: list[dict[str, str]], max_tokens: int) -> ChatReply:
        body = {
            "model": profile.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        completion = await _post_upstream(_client(), url, headers, body, profile)
        _record_usage_outcome(
            profile.name, USAGE_SURFACE, tenant.tenant_id, started, completion, tenant.api_key_id
        )
        if isinstance(completion, JSONResponse):
            raise UpstreamError(completion)
        recency.stamp_served_profile(profile.name)
        if get_settings().fix_mojibake:
            completion = fix_completion_content(completion)
        try:
            choice = completion["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise UpstreamError(
                _error("upstream returned no choices", 502, "upstream_error")
            ) from exc
        return ChatReply(str(content), choice.get("finish_reason") == "length")

    return chat


# -- helpers -------------------------------------------------------------------


def _error(
    message: str, status_code: int, error_type: str = "invalid_request_error"
) -> JSONResponse:
    from docie_bench.openai_protocol import openai_error

    return openai_error(message, status_code=status_code, error_type=error_type)


async def _source_text(file: UploadFile | None, text: str | None, label: str = "") -> str:
    if file is not None and file.filename:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise TransformError(f"{label}file is larger than 25 MB", status_code=413)
        return await engine.document_text(file.filename, data)
    if text and text.strip():
        if len(text) > MAX_TEXT_CHARS:
            raise TransformError(f"{label}text is longer than {MAX_TEXT_CHARS} characters", 413)
        return text
    raise TransformError(f"provide {label}text or a file")


async def _resolve(
    model: str, tenant: TenantContext
) -> tuple[ServedModel, Chat] | JSONResponse:
    resolved = await resolve_model(model)
    if isinstance(resolved, JSONResponse):
        return resolved
    if resolved.kind != "passthrough":
        return _error(
            f"model {model!r} is a {resolved.kind!r} solution profile, not a chat model", 400
        )
    served = ServedModel(
        model=model,
        served_model=resolved.model,
        served_by=resolved.served_by_deployment,
        context_length=context_length_for(resolved),
    )
    return served, chat_for(resolved, tenant)


def _glossary_terms(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, list):
            return [str(v) for v in value if str(v).strip()]
    return [line.strip() for line in stripped.splitlines() if line.strip()]


def _error_message(response: JSONResponse) -> str:
    try:
        body = json.loads(bytes(response.body))
        return str(body["error"]["message"])
    except (ValueError, KeyError, TypeError):
        pass
    try:
        return str(json.loads(bytes(response.body)).get("message"))
    except (ValueError, AttributeError):
        return f"HTTP {response.status_code}"


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


# -- routes --------------------------------------------------------------------

OptionalFile = Annotated[UploadFile | None, File()]


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_document(
    tenant: TenantParam,
    model: Annotated[str, Form(min_length=1)],
    file: OptionalFile = None,
    text: Annotated[str | None, Form()] = None,
    style: Annotated[Literal["brief", "executive", "bullet", "structured"], Form()] = "brief",
    length: Annotated[Literal["short", "medium", "long"], Form()] = "medium",
    language: Annotated[str, Form()] = "auto",
) -> Any:
    """Summarize a file or text; long documents are map-reduced to fit the model's context."""
    started = time.perf_counter()
    try:
        source = await _source_text(file, text)
        resolved = await _resolve(model, tenant)
        if isinstance(resolved, JSONResponse):
            return resolved
        served, chat = resolved
        result = await engine.summarize(
            source,
            chat,
            style=style,
            length=length,
            language=language,
            context_length=served.context_length,
        )
    except TransformError as exc:
        return _error(str(exc), exc.status_code)
    except UpstreamError as exc:
        return exc.response
    return SummarizeResponse(
        summary=result.summary,
        key_facts=result.key_facts,
        style=style,
        length=length,
        language=language,
        input_chars=len(source),
        chunks=result.chunks,
        calls=result.calls,
        latency_ms=_elapsed_ms(started),
        model=served,
        warnings=result.warnings,
    )


@router.post("/translate", response_model=TranslateResponse)
async def translate_document(
    tenant: TenantParam,
    model: Annotated[str, Form(min_length=1)],
    target: Annotated[str, Form(min_length=2)],
    file: OptionalFile = None,
    text: Annotated[str | None, Form()] = None,
    source: Annotated[str, Form()] = "auto",
    preserve_formatting: Annotated[bool, Form()] = True,
    glossary: Annotated[
        str | None, Form(description="Terms kept verbatim: one per line, or a JSON list")
    ] = None,
) -> Any:
    """Translate a file or text chunk by chunk, keeping layout and glossary terms intact."""
    started = time.perf_counter()
    terms = _glossary_terms(glossary)
    try:
        source_text = await _source_text(file, text)
        resolved = await _resolve(model, tenant)
        if isinstance(resolved, JSONResponse):
            return resolved
        served, chat = resolved
        result = await engine.translate(
            source_text,
            chat,
            target=target,
            source=source,
            preserve_formatting=preserve_formatting,
            glossary=terms,
            context_length=served.context_length,
        )
    except TransformError as exc:
        return _error(str(exc), exc.status_code)
    except UpstreamError as exc:
        return exc.response
    return TranslateResponse(
        translation=result.translation,
        source_language=source,
        target_language=target,
        input_chars=len(source_text),
        chunks=result.chunks,
        calls=result.calls,
        glossary=[
            GlossaryItem(
                term=g.term,
                source_count=g.source_count,
                output_count=g.output_count,
                preserved=g.preserved,
            )
            for g in result.glossary
        ],
        latency_ms=_elapsed_ms(started),
        model=served,
        warnings=result.warnings,
    )


@router.post("/compare", response_model=CompareResponse)
async def compare_documents(
    tenant: TenantParam,
    file_a: OptionalFile = None,
    file_b: OptionalFile = None,
    text_a: Annotated[str | None, Form()] = None,
    text_b: Annotated[str | None, Form()] = None,
    granularity: Annotated[Literal["paragraph", "sentence"], Form()] = "paragraph",
    model: Annotated[str | None, Form()] = None,
) -> Any:
    """Diff two versions; with ``model`` set, also list the material changes."""
    started = time.perf_counter()
    try:
        left = await _source_text(file_a, text_a, "the original ")
        right = await _source_text(file_b, text_b, "the revised ")
        diff = await asyncio.to_thread(compare_engine.diff_texts, left, right, granularity)
    except TransformError as exc:
        return _error(str(exc), exc.status_code)
    changes: list[ChangeView] | None = None
    served: ServedModel | None = None
    warnings: list[str] = []
    resolved = await _resolve(model, tenant) if model else None
    if isinstance(resolved, JSONResponse):
        # The diff needs no model: a cold or unknown model degrades to a warning.
        warnings.append(f"change summary unavailable: {_error_message(resolved)}")
    elif resolved is not None:
        served, chat = resolved
        try:
            found, warnings = await compare_engine.semantic_changes(
                diff, chat, context_length=served.context_length
            )
            changes = [ChangeView(**dataclasses.asdict(c)) for c in found]
        except TransformError as exc:
            warnings.append(f"change summary unavailable: {exc}")
        except UpstreamError as exc:
            warnings.append(f"change summary unavailable: {_error_message(exc.response)}")
    return CompareResponse(
        granularity=granularity,
        stats=CompareStats(
            added=diff.added,
            removed=diff.removed,
            changed=diff.changed,
            unchanged=diff.unchanged,
            similarity=diff.similarity,
        ),
        rows=[DiffRowView(**dataclasses.asdict(r)) for r in diff.rows],
        changes=changes,
        latency_ms=_elapsed_ms(started),
        model=served,
        warnings=warnings,
    )
