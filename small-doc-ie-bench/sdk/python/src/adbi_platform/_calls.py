"""Request builders: one function per route, shared by the sync and async clients."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from pydantic import BaseModel

from . import models as m
from ._core import Call, FileInput, compact, file_b64, items, multipart_file


def _seg(value: str) -> str:
    return quote(value, safe="")


def _dump(spec: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(spec, BaseModel):
        return spec.model_dump(mode="json", exclude_none=True)
    return dict(spec)


def _source(
    file: FileInput | None, text: str | None, filename: str | None
) -> dict[str, Any]:
    if (file is None) == (text is None):
        raise ValueError("pass exactly one of 'file' or 'text'")
    return {"text": text} if text is not None else file_b64(file, filename)  # type: ignore[arg-type]


# ---- Extraction ----------------------------------------------------------------


def extract_file(
    file: FileInput,
    *,
    filename: str | None,
    schema_name: str,
    model_profile: str | None,
    routing_policy: str | None,
    ocr_backend: str | None,
    language: str | None,
) -> Call[m.ExtractionResult]:
    return Call(
        "POST",
        "/v1/extract/file",
        m.ExtractionResult.model_validate,
        files=multipart_file(file, filename),
        data={
            "schema_name": schema_name,
            "model_profile": model_profile,
            "routing_policy": routing_policy,
            "ocr_backend": ocr_backend,
            "language": language,
        },
    )


def extract_text(text: str, **fields: Any) -> Call[m.ExtractionResult]:
    if isinstance(fields.get("dynamic_schema"), BaseModel):
        fields["dynamic_schema"] = _dump(fields["dynamic_schema"])
    return Call(
        "POST",
        "/v1/extract/text",
        m.ExtractionResult.model_validate,
        json={"text": text, **compact(**fields)},
    )


def extract_stream(
    file: FileInput | None, text: str | None, filename: str | None, **fields: Any
) -> Call[m.ExtractStreamEvent]:
    return Call(
        "POST",
        "/v1/extract/stream",
        m.ExtractStreamEvent.model_validate,
        json={**_source(file, text, filename), **compact(**fields)},
        extra_headers={"Accept": "text/event-stream"},
    )


def extract_studio(
    file: FileInput | None,
    text: str | None,
    filename: str | None,
    dynamic_schema: m.DynamicSchema | dict[str, Any] | None,
    **fields: Any,
) -> Call[m.StudioTrigger]:
    body = {**_source(file, text, filename), **compact(**fields)}
    if dynamic_schema is not None:
        body["dynamic_schema"] = _dump(dynamic_schema)
    return Call("POST", "/v1/studio/extract", m.StudioTrigger.model_validate, json=body)


def studio_runs(event_id: str) -> Call[list[m.StudioRun]]:
    return Call(
        "GET",
        f"/v1/studio/runs/{_seg(event_id)}",
        lambda body: [m.StudioRun.model_validate(r) for r in items(body, "runs")],
        retry=True,
    )


# ---- Schemas -------------------------------------------------------------------

_SCHEMAS = "/v1/studio/schemas/dynamic"


def schema_create(spec: m.DynamicSchema | dict[str, Any]) -> Call[m.SavedSchema]:
    return Call("POST", _SCHEMAS, m.SavedSchema.model_validate, json=_dump(spec))


def schema_update(spec: m.DynamicSchema | dict[str, Any]) -> Call[m.SavedSchema]:
    body = _dump(spec)
    return Call(
        "PUT",
        f"{_SCHEMAS}/{_seg(str(body.get('document_type', '')))}",
        m.SavedSchema.model_validate,
        json=body,
        retry=True,
    )


def schema_get(name: str) -> Call[m.SavedSchema]:
    return Call("GET", f"{_SCHEMAS}/{_seg(name)}", m.SavedSchema.model_validate, retry=True)


def schema_list() -> Call[list[m.SavedSchema]]:
    return Call(
        "GET",
        _SCHEMAS,
        lambda body: [m.SavedSchema.model_validate(s) for s in items(body, "schemas")],
        retry=True,
    )


def schema_delete(name: str) -> Call[None]:
    return Call("DELETE", f"{_SCHEMAS}/{_seg(name)}", lambda _: None, retry=True)


# ---- Inference -----------------------------------------------------------------


def chat_create(
    model: str, messages: list[dict[str, Any]], **kwargs: Any
) -> Call[m.ChatCompletion]:
    return Call(
        "POST",
        "/v1/chat/completions",
        m.ChatCompletion.model_validate,
        json={"model": model, "messages": messages, **compact(**kwargs)},
    )


def chat_stream(
    model: str, messages: list[dict[str, Any]], **kwargs: Any
) -> Call[m.ChatCompletionChunk]:
    return Call(
        "POST",
        "/v1/chat/completions",
        m.ChatCompletionChunk.model_validate,
        json={"model": model, "messages": messages, **compact(**kwargs), "stream": True},
        extra_headers={"Accept": "text/event-stream"},
    )


def embeddings_create(
    model: str, input: str | list[str], **kwargs: Any  # noqa: A002 - OpenAI parameter name
) -> Call[m.EmbeddingResponse]:
    return Call(
        "POST",
        "/v1/embeddings",
        m.EmbeddingResponse.model_validate,
        json={"model": model, "input": input, **compact(**kwargs)},
        retry=True,
    )


def rerank(
    model: str, query: str, documents: list[str], top_n: int | None, **kwargs: Any
) -> Call[m.RerankResponse]:
    return Call(
        "POST",
        "/v1/rerank",
        m.RerankResponse.model_validate,
        json={"model": model, "query": query, "documents": documents,
              **compact(top_n=top_n, **kwargs)},
        retry=True,
    )


# ---- Document Intelligence -----------------------------------------------------


def parse_strategies() -> Call[list[m.ParseStrategy]]:
    return Call(
        "GET",
        "/v1/documents/parse/strategies",
        lambda body: [m.ParseStrategy.model_validate(s) for s in items(body, "strategies")],
        retry=True,
    )


def documents_parse(
    file: FileInput,
    filename: str | None,
    strategy: str | None,
    pages: str | None,
    language: str | None,
    formats: list[str] | None,
) -> Call[m.ParseResult]:
    return Call(
        "POST",
        "/v1/documents/parse",
        m.ParseResult.model_validate,
        files=multipart_file(file, filename),
        data={
            "strategy": strategy,
            "pages": pages,
            "language": language,
            "formats": ",".join(formats) if formats else None,
        },
        retry=True,
    )


def chunk_strategies() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/documents/chunk/strategies", lambda body: items(body), retry=True)


def documents_chunk(
    text: str | None,
    markdown: str | None,
    pages: list[Any] | None,
    strategy: str,
    params: dict[str, Any] | None,
) -> Call[m.ChunkResult]:
    sources = compact(text=text, markdown=markdown, pages=pages)
    if len(sources) != 1:
        raise ValueError("pass exactly one of 'text', 'markdown' or 'pages'")
    if pages is not None:
        sources["pages"] = [_dump(p) for p in pages]
    return Call(
        "POST",
        "/v1/documents/chunk",
        m.ChunkResult.model_validate,
        json={**sources, "strategy": strategy, "params": params or {}},
        retry=True,
    )


def embed_models() -> Call[list[dict[str, Any]]]:
    return Call("GET", "/v1/documents/embed/models", lambda body: items(body), retry=True)


def documents_embed(
    model: str,
    texts: str | list[str] | None,
    chunks: list[Any] | None,
    file: FileInput | None,
    filename: str | None,
    **kwargs: Any,
) -> Call[m.DocumentEmbeddings]:
    given = [x for x in (texts, chunks, file) if x is not None]
    if len(given) != 1:
        raise ValueError("pass exactly one of 'texts', 'chunks' or 'file'")
    body: dict[str, Any] = {"model": model}
    if texts is not None:
        body["texts"] = [texts] if isinstance(texts, str) else texts
    elif chunks is not None:
        body["chunks"] = [_dump(c) for c in chunks]
    else:
        body["file"] = file_b64(file, filename)  # type: ignore[arg-type]
    return Call(
        "POST",
        "/v1/documents/embed",
        m.DocumentEmbeddings.model_validate,
        json={**body, **compact(**kwargs)},
        retry=True,
    )


# ---- AI Security ---------------------------------------------------------------


def detect_pii(text: str | list[str], **kwargs: Any) -> Call[m.PiiDetection]:
    source = {"text": text} if isinstance(text, str) else {"texts": text}
    return Call(
        "POST",
        "/v1/security/pii/detect",
        m.PiiDetection.model_validate,
        json={**source, **compact(**kwargs)},
        retry=True,
    )


def anonymize(
    text: str,
    operator: str,
    operators: dict[str, Any] | None,
    **kwargs: Any,
) -> Call[m.AnonymizeResult]:
    per_type = {
        name: {"op": value} if isinstance(value, str) else value
        for name, value in (operators or {}).items()
    }
    return Call(
        "POST",
        "/v1/security/anonymize",
        m.AnonymizeResult.model_validate,
        json={
            "text": text,
            "default_operator": {"op": operator},
            **compact(operators=per_type or None, **kwargs),
        },
    )


def deanonymize(text: str, vault_token: str) -> Call[m.DeanonymizeResult]:
    return Call(
        "POST",
        "/v1/security/deanonymize",
        m.DeanonymizeResult.model_validate,
        json={"text": text, "vault_token": vault_token},
    )


def check_guardrails(text: str, **kwargs: Any) -> Call[m.GuardrailVerdict]:
    return Call(
        "POST",
        "/v1/security/guardrails/check",
        m.GuardrailVerdict.model_validate,
        json={"text": text, **compact(**kwargs)},
        retry=True,
    )


def audit(**filters: Any) -> Call[m.AuditPage]:
    return Call(
        "GET", "/v1/security/audit", m.AuditPage.model_validate, params=filters, retry=True
    )


# ---- Workflows -----------------------------------------------------------------

_WF = "/v1/workflows"


def _workflow_body(spec: m.Workflow | dict[str, Any]) -> dict[str, Any]:
    body = _dump(spec)
    return {k: body[k] for k in ("name", "description", "steps", "enabled") if k in body}


def workflow_list() -> Call[list[m.Workflow]]:
    return Call(
        "GET",
        _WF,
        lambda body: [m.Workflow.model_validate(w) for w in items(body, "workflows")],
        retry=True,
    )


def workflow_get(name: str) -> Call[m.Workflow]:
    return Call("GET", f"{_WF}/{_seg(name)}", m.Workflow.model_validate, retry=True)


def workflow_create(spec: m.Workflow | dict[str, Any]) -> Call[m.Workflow]:
    return Call("POST", _WF, m.Workflow.model_validate, json=_workflow_body(spec))


def workflow_update(spec: m.Workflow | dict[str, Any]) -> Call[m.Workflow]:
    body = _workflow_body(spec)
    return Call(
        "PUT",
        f"{_WF}/{_seg(str(body.get('name', '')))}",
        m.Workflow.model_validate,
        json=body,
        retry=True,
    )


def workflow_delete(name: str) -> Call[None]:
    return Call("DELETE", f"{_WF}/{_seg(name)}", lambda _: None, retry=True)


def workflow_validate(spec: m.Workflow | dict[str, Any]) -> Call[dict[str, Any]]:
    return Call(
        "POST", f"{_WF}/validate", lambda body: dict(body or {}), json=_workflow_body(spec),
        retry=True,
    )


def workflow_run(
    name: str,
    input: dict[str, Any] | None,  # noqa: A002
    spec: m.Workflow | dict[str, Any] | None,
) -> Call[m.RunStarted]:
    body: dict[str, Any] = {"input": input or {}}
    if spec is not None:
        body["spec"] = _workflow_body(spec)
    return Call("POST", f"{_WF}/{_seg(name)}/runs", m.RunStarted.model_validate, json=body)


def run_list(
    workflow: str | None, status: str | None, limit: int | None
) -> Call[list[m.WorkflowRun]]:
    return Call(
        "GET",
        f"{_WF}/runs",
        lambda body: [m.WorkflowRun.model_validate(r) for r in items(body, "runs")],
        params={"workflow": workflow, "status": status, "limit": limit},
        retry=True,
    )


def run_get(run_id: str) -> Call[m.WorkflowRun]:
    return Call("GET", f"{_WF}/runs/{_seg(run_id)}", m.WorkflowRun.model_validate, retry=True)


def run_cancel(run_id: str) -> Call[m.WorkflowRun]:
    return Call("POST", f"{_WF}/runs/{_seg(run_id)}/cancel", m.WorkflowRun.model_validate)


_SCHED = f"{_WF}/schedules"


def schedule_list() -> Call[list[m.Schedule]]:
    return Call(
        "GET",
        _SCHED,
        lambda body: [m.Schedule.model_validate(s) for s in items(body, "schedules")],
        retry=True,
    )


def schedule_get(schedule_id: str) -> Call[m.Schedule]:
    return Call("GET", f"{_SCHED}/{_seg(schedule_id)}", m.Schedule.model_validate, retry=True)


def schedule_create(
    name: str,
    workflow: str,
    cron: str,
    timezone: str,
    input: dict[str, Any] | None,  # noqa: A002
    enabled: bool,
) -> Call[m.Schedule]:
    return Call(
        "POST",
        _SCHED,
        m.Schedule.model_validate,
        json={
            "name": name,
            "workflow": workflow,
            "cron": cron,
            "timezone": timezone,
            "input": input or {},
            "enabled": enabled,
        },
    )


def schedule_update(schedule_id: str, **changes: Any) -> Call[m.Schedule]:
    return Call(
        "PUT",
        f"{_SCHED}/{_seg(schedule_id)}",
        m.Schedule.model_validate,
        json=compact(**changes),
        retry=True,
    )


def schedule_delete(schedule_id: str) -> Call[None]:
    return Call("DELETE", f"{_SCHED}/{_seg(schedule_id)}", lambda _: None, retry=True)


def schedule_preview(cron: str, timezone: str, count: int | None) -> Call[m.SchedulePreview]:
    return Call(
        "GET",
        f"{_SCHED}/preview",
        m.SchedulePreview.model_validate,
        params={"cron": cron, "timezone": timezone, "count": count},
        retry=True,
    )


def schedule_trigger(schedule_id: str) -> Call[m.ScheduleTriggered]:
    return Call(
        "POST", f"{_SCHED}/{_seg(schedule_id)}/trigger", m.ScheduleTriggered.model_validate
    )
