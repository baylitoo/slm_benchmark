"""``Client`` (sync) and ``AsyncClient``: thin namespaces over the shared request builders."""

from __future__ import annotations

import asyncio
import builtins
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, Literal, overload

import httpx

from . import _calls as c
from . import models as m
from ._core import FileInput
from ._errors import AdbiError, ConflictError
from ._http import AsyncHTTP, SyncHTTP

# ======================================================================= sync


class Extract:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def file(
        self,
        file: FileInput,
        *,
        schema_name: str = "invoice",
        filename: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
    ) -> m.ExtractionResult:
        """Extract a document (path, bytes or binary file) with a registered schema."""
        return self._http.run(
            c.extract_file(
                file,
                filename=filename,
                schema_name=schema_name,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
            )
        )

    def text(
        self,
        text: str,
        *,
        schema_name: str = "invoice",
        dynamic_schema: m.DynamicSchema | dict[str, Any] | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        language: str | None = None,
        **kwargs: Any,
    ) -> m.ExtractionResult:
        """Extract already-OCR'd text. A ``dynamic_schema`` runs without saving it."""
        return self._http.run(
            c.extract_text(
                text,
                schema_name=schema_name,
                schema_mode="dynamic" if dynamic_schema is not None else None,
                dynamic_schema=dynamic_schema,
                model_profile=model_profile,
                routing_policy=routing_policy,
                language=language,
                **kwargs,
            )
        )

    def stream(
        self,
        file: FileInput | None = None,
        *,
        text: str | None = None,
        filename: str | None = None,
        schema_name: str | None = None,
        dynamic_schema_name: str | None = None,
        deployment: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
        **kwargs: Any,
    ) -> Iterator[m.ExtractStreamEvent]:
        """Stream extraction events; the last one has ``type == "result"``.

        Raises ``StreamError`` if the server reports a failure mid-stream and
        ``ModelLoadingError`` if the model is cold (retry after ``eta_seconds``).
        """
        return self._http.stream(
            c.extract_stream(
                file,
                text,
                filename,
                schema_name=schema_name,
                dynamic_schema_name=dynamic_schema_name,
                deployment=deployment,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
                **kwargs,
            )
        )

    def stream_result(self, file: FileInput | None = None, **kwargs: Any) -> m.ExtractionResult:
        """Run ``stream`` to completion and return its final result."""
        for event in self.stream(file, **kwargs):
            if event.type == "result" and event.result is not None:
                return event.result
        raise AdbiError("stream ended without a result event")

    def studio(
        self,
        file: FileInput | None = None,
        *,
        text: str | None = None,
        filename: str | None = None,
        dynamic_schema: m.DynamicSchema | dict[str, Any] | None = None,
        dynamic_schema_name: str | None = None,
        schema_name: str | None = None,
        deployment: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
    ) -> m.StudioTrigger:
        """Queue a durable (Inngest) extraction; poll it with ``studio_runs``/``studio_wait``."""
        return self._http.run(
            c.extract_studio(
                file,
                text,
                filename,
                dynamic_schema,
                dynamic_schema_name=dynamic_schema_name,
                schema_name=schema_name,
                deployment=deployment,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
            )
        )

    def studio_runs(self, event_id: str) -> list[m.StudioRun]:
        return self._http.run(c.studio_runs(event_id))

    def studio_wait(
        self, event_id: str, *, timeout: float = 600.0, poll_interval: float = 2.0
    ) -> m.StudioRun:
        """Poll a queued extraction until it completes or fails."""
        deadline = time.monotonic() + timeout
        while True:
            runs = self.studio_runs(event_id)
            if runs and _studio_finished(runs[0]):
                return runs[0]
            if time.monotonic() >= deadline:
                raise AdbiError(f"extraction {event_id} not finished after {timeout}s")
            time.sleep(poll_interval)


def _studio_finished(run: m.StudioRun) -> bool:
    return (run.status or "").lower() in {"completed", "failed", "cancelled"}


class Schemas:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def save(
        self, spec: m.DynamicSchema | dict[str, Any], *, overwrite: bool = False
    ) -> m.SavedSchema:
        """Save a schema under its ``document_type``; ``overwrite`` updates an existing one."""
        try:
            return self._http.run(c.schema_create(spec))
        except ConflictError:
            if not overwrite:
                raise
            return self._http.run(c.schema_update(spec))

    def get(self, name: str) -> m.SavedSchema:
        return self._http.run(c.schema_get(name))

    def list(self) -> list[m.SavedSchema]:
        return self._http.run(c.schema_list())

    def delete(self, name: str) -> None:
        self._http.run(c.schema_delete(name))


class Completions:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    @overload
    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        stream: Literal[False] = False,
        **kwargs: Any,
    ) -> m.ChatCompletion: ...

    @overload
    def create(
        self, *, model: str, messages: list[dict[str, Any]], stream: Literal[True], **kwargs: Any
    ) -> Iterator[m.ChatCompletionChunk]: ...

    def create(
        self, *, model: str, messages: list[dict[str, Any]], stream: bool = False, **kwargs: Any
    ) -> m.ChatCompletion | Iterator[m.ChatCompletionChunk]:
        """OpenAI-compatible chat completion on a deployed model."""
        if stream:
            return self._http.stream(c.chat_stream(model, messages, **kwargs))
        return self._http.run(c.chat_create(model, messages, **kwargs))


class Chat:
    def __init__(self, http: SyncHTTP) -> None:
        self.completions = Completions(http)


class Embeddings:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def create(
        self, *, model: str, input: str | list[str], **kwargs: Any  # noqa: A002
    ) -> m.EmbeddingResponse:
        return self._http.run(c.embeddings_create(model, input, **kwargs))


class Documents:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def parse(
        self,
        file: FileInput,
        *,
        strategy: str | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> m.ParseResult:
        """Document to pages, text, markdown and layout blocks."""
        return self._http.run(c.documents_parse(file, filename, strategy, **kwargs))

    def chunk(
        self,
        text: str | None = None,
        *,
        markdown: str | None = None,
        pages: list[dict[str, Any]] | None = None,
        strategy: str = "sentence",
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> m.ChunkResult:
        """Split text, markdown or parsed pages (``fixed``, ``sentence``, ``markdown``,
        ``hierarchical``, ``semantic``)."""
        return self._http.run(
            c.documents_chunk(text, markdown, pages, strategy, params, **kwargs)
        )

    def embed(
        self,
        input: str | list[str] | None = None,  # noqa: A002
        *,
        file: FileInput | None = None,
        filename: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> m.DocumentEmbeddings:
        """Vectorize text chunks, or a page image / PDF with a multimodal model."""
        return self._http.run(c.documents_embed(input, file, filename, model, **kwargs))


class Security:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def detect_pii(
        self,
        text: str,
        *,
        entities: list[str] | None = None,
        threshold: float | None = None,
        **kwargs: Any,
    ) -> m.PiiDetection:
        return self._http.run(c.detect_pii(text, entities, threshold, **kwargs))

    def anonymize(
        self,
        text: str,
        *,
        strategy: str = "placeholder",
        entities: list[str] | None = None,
        **kwargs: Any,
    ) -> m.AnonymizeResult:
        """Replace personal data; keep ``result.token`` to restore it with ``deanonymize``."""
        return self._http.run(c.anonymize(text, strategy, entities, **kwargs))

    def deanonymize(self, text: str, *, token: str, **kwargs: Any) -> m.DeanonymizeResult:
        return self._http.run(c.deanonymize(text, token, **kwargs))

    def check_guardrails(self, text: str, **kwargs: Any) -> m.GuardrailVerdict:
        """Prompt-injection and jailbreak verdict for a prompt."""
        return self._http.run(c.check_guardrails(text, **kwargs))

    def audit(self, *, limit: int | None = None, **filters: Any) -> list[m.AuditEntry]:
        return self._http.run(c.audit(limit, **filters))


class Schedules:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http

    def list(self, *, workflow: str | None = None) -> list[m.Schedule]:
        return self._http.run(c.schedule_list(workflow))

    def create(
        self,
        workflow: str,
        *,
        cron: str,
        timezone: str = "UTC",
        input: dict[str, Any] | None = None,  # noqa: A002
        enabled: bool = True,
    ) -> m.Schedule:
        return self._http.run(c.schedule_create(workflow, cron, timezone, input, enabled))

    def update(self, schedule_id: str, **changes: Any) -> m.Schedule:
        return self._http.run(c.schedule_update(schedule_id, **changes))

    def delete(self, schedule_id: str) -> None:
        self._http.run(c.schedule_delete(schedule_id))


class Workflows:
    def __init__(self, http: SyncHTTP) -> None:
        self._http = http
        self.schedules = Schedules(http)

    def list(self) -> list[m.Workflow]:
        return self._http.run(c.workflow_list())

    def get(self, name: str) -> m.Workflow:
        return self._http.run(c.workflow_get(name))

    def save(self, spec: m.Workflow | dict[str, Any]) -> m.Workflow:
        """Create the workflow, or update it if one with that name exists."""
        try:
            return self._http.run(c.workflow_create(spec))
        except ConflictError:
            return self._http.run(c.workflow_update(spec))

    def delete(self, name: str) -> None:
        self._http.run(c.workflow_delete(name))

    def run(self, name: str, input: dict[str, Any] | None = None) -> m.WorkflowRun:  # noqa: A002
        return self._http.run(c.workflow_run(name, input))

    def runs(
        self,
        *,
        workflow: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> builtins.list[m.WorkflowRun]:
        return self._http.run(c.run_list(workflow, status, limit))

    def get_run(self, run_id: str) -> m.WorkflowRun:
        return self._http.run(c.run_get(run_id))

    def wait(
        self, run_id: str, *, timeout: float = 600.0, poll_interval: float = 2.0
    ) -> m.WorkflowRun:
        """Poll a run until it succeeds, fails or is cancelled."""
        deadline = time.monotonic() + timeout
        while True:
            run = self.get_run(run_id)
            if run.done:
                return run
            if time.monotonic() >= deadline:
                raise AdbiError(f"workflow run {run_id} still {run.status} after {timeout}s")
            time.sleep(poll_interval)


class Client:
    """Synchronous client for the ADBI AI Platform API.

    ``base_url`` and ``api_key`` fall back to ``ADBI_BASE_URL`` / ``ADBI_API_KEY``.
    Idempotent calls are retried ``max_retries`` times on 502/503/504 and
    connection failures, with exponential backoff starting at ``retry_backoff``.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = SyncHTTP(
            base_url,
            api_key,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            transport=transport,
            headers=headers,
        )
        self.extract = Extract(self._http)
        self.schemas = Schemas(self._http)
        self.chat = Chat(self._http)
        self.embeddings = Embeddings(self._http)
        self.documents = Documents(self._http)
        self.security = Security(self._http)
        self.workflows = Workflows(self._http)

    def rerank(
        self, *, model: str, query: str, documents: list[str], top_n: int | None = None,
        **kwargs: Any,
    ) -> m.RerankResponse:
        return self._http.run(c.rerank(model, query, documents, top_n, **kwargs))

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ====================================================================== async


class AsyncExtract:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def file(
        self,
        file: FileInput,
        *,
        schema_name: str = "invoice",
        filename: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
    ) -> m.ExtractionResult:
        return await self._http.run(
            c.extract_file(
                file,
                filename=filename,
                schema_name=schema_name,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
            )
        )

    async def text(
        self,
        text: str,
        *,
        schema_name: str = "invoice",
        dynamic_schema: m.DynamicSchema | dict[str, Any] | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        language: str | None = None,
        **kwargs: Any,
    ) -> m.ExtractionResult:
        return await self._http.run(
            c.extract_text(
                text,
                schema_name=schema_name,
                schema_mode="dynamic" if dynamic_schema is not None else None,
                dynamic_schema=dynamic_schema,
                model_profile=model_profile,
                routing_policy=routing_policy,
                language=language,
                **kwargs,
            )
        )

    def stream(
        self,
        file: FileInput | None = None,
        *,
        text: str | None = None,
        filename: str | None = None,
        schema_name: str | None = None,
        dynamic_schema_name: str | None = None,
        deployment: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[m.ExtractStreamEvent]:
        return self._http.stream(
            c.extract_stream(
                file,
                text,
                filename,
                schema_name=schema_name,
                dynamic_schema_name=dynamic_schema_name,
                deployment=deployment,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
                **kwargs,
            )
        )

    async def stream_result(
        self, file: FileInput | None = None, **kwargs: Any
    ) -> m.ExtractionResult:
        async for event in self.stream(file, **kwargs):
            if event.type == "result" and event.result is not None:
                return event.result
        raise AdbiError("stream ended without a result event")

    async def studio(
        self,
        file: FileInput | None = None,
        *,
        text: str | None = None,
        filename: str | None = None,
        dynamic_schema: m.DynamicSchema | dict[str, Any] | None = None,
        dynamic_schema_name: str | None = None,
        schema_name: str | None = None,
        deployment: str | None = None,
        model_profile: str | None = None,
        routing_policy: str | None = None,
        ocr_backend: str | None = None,
        language: str | None = None,
    ) -> m.StudioTrigger:
        return await self._http.run(
            c.extract_studio(
                file,
                text,
                filename,
                dynamic_schema,
                dynamic_schema_name=dynamic_schema_name,
                schema_name=schema_name,
                deployment=deployment,
                model_profile=model_profile,
                routing_policy=routing_policy,
                ocr_backend=ocr_backend,
                language=language,
            )
        )

    async def studio_runs(self, event_id: str) -> list[m.StudioRun]:
        return await self._http.run(c.studio_runs(event_id))

    async def studio_wait(
        self, event_id: str, *, timeout: float = 600.0, poll_interval: float = 2.0
    ) -> m.StudioRun:
        deadline = time.monotonic() + timeout
        while True:
            runs = await self.studio_runs(event_id)
            if runs and _studio_finished(runs[0]):
                return runs[0]
            if time.monotonic() >= deadline:
                raise AdbiError(f"extraction {event_id} not finished after {timeout}s")
            await asyncio.sleep(poll_interval)


class AsyncSchemas:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def save(
        self, spec: m.DynamicSchema | dict[str, Any], *, overwrite: bool = False
    ) -> m.SavedSchema:
        try:
            return await self._http.run(c.schema_create(spec))
        except ConflictError:
            if not overwrite:
                raise
            return await self._http.run(c.schema_update(spec))

    async def get(self, name: str) -> m.SavedSchema:
        return await self._http.run(c.schema_get(name))

    async def list(self) -> list[m.SavedSchema]:
        return await self._http.run(c.schema_list())

    async def delete(self, name: str) -> None:
        await self._http.run(c.schema_delete(name))


class AsyncCompletions:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        stream: Literal[False] = False,
        **kwargs: Any,
    ) -> m.ChatCompletion: ...

    @overload
    async def create(
        self, *, model: str, messages: list[dict[str, Any]], stream: Literal[True], **kwargs: Any
    ) -> AsyncIterator[m.ChatCompletionChunk]: ...

    async def create(
        self, *, model: str, messages: list[dict[str, Any]], stream: bool = False, **kwargs: Any
    ) -> m.ChatCompletion | AsyncIterator[m.ChatCompletionChunk]:
        if stream:
            return self._http.stream(c.chat_stream(model, messages, **kwargs))
        return await self._http.run(c.chat_create(model, messages, **kwargs))


class AsyncChat:
    def __init__(self, http: AsyncHTTP) -> None:
        self.completions = AsyncCompletions(http)


class AsyncEmbeddings:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def create(
        self, *, model: str, input: str | list[str], **kwargs: Any  # noqa: A002
    ) -> m.EmbeddingResponse:
        return await self._http.run(c.embeddings_create(model, input, **kwargs))


class AsyncDocuments:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def parse(
        self,
        file: FileInput,
        *,
        strategy: str | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> m.ParseResult:
        return await self._http.run(c.documents_parse(file, filename, strategy, **kwargs))

    async def chunk(
        self,
        text: str | None = None,
        *,
        markdown: str | None = None,
        pages: list[dict[str, Any]] | None = None,
        strategy: str = "sentence",
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> m.ChunkResult:
        return await self._http.run(
            c.documents_chunk(text, markdown, pages, strategy, params, **kwargs)
        )

    async def embed(
        self,
        input: str | list[str] | None = None,  # noqa: A002
        *,
        file: FileInput | None = None,
        filename: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> m.DocumentEmbeddings:
        return await self._http.run(c.documents_embed(input, file, filename, model, **kwargs))


class AsyncSecurity:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def detect_pii(
        self,
        text: str,
        *,
        entities: list[str] | None = None,
        threshold: float | None = None,
        **kwargs: Any,
    ) -> m.PiiDetection:
        return await self._http.run(c.detect_pii(text, entities, threshold, **kwargs))

    async def anonymize(
        self,
        text: str,
        *,
        strategy: str = "placeholder",
        entities: list[str] | None = None,
        **kwargs: Any,
    ) -> m.AnonymizeResult:
        return await self._http.run(c.anonymize(text, strategy, entities, **kwargs))

    async def deanonymize(self, text: str, *, token: str, **kwargs: Any) -> m.DeanonymizeResult:
        return await self._http.run(c.deanonymize(text, token, **kwargs))

    async def check_guardrails(self, text: str, **kwargs: Any) -> m.GuardrailVerdict:
        return await self._http.run(c.check_guardrails(text, **kwargs))

    async def audit(self, *, limit: int | None = None, **filters: Any) -> list[m.AuditEntry]:
        return await self._http.run(c.audit(limit, **filters))


class AsyncSchedules:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http

    async def list(self, *, workflow: str | None = None) -> list[m.Schedule]:
        return await self._http.run(c.schedule_list(workflow))

    async def create(
        self,
        workflow: str,
        *,
        cron: str,
        timezone: str = "UTC",
        input: dict[str, Any] | None = None,  # noqa: A002
        enabled: bool = True,
    ) -> m.Schedule:
        return await self._http.run(c.schedule_create(workflow, cron, timezone, input, enabled))

    async def update(self, schedule_id: str, **changes: Any) -> m.Schedule:
        return await self._http.run(c.schedule_update(schedule_id, **changes))

    async def delete(self, schedule_id: str) -> None:
        await self._http.run(c.schedule_delete(schedule_id))


class AsyncWorkflows:
    def __init__(self, http: AsyncHTTP) -> None:
        self._http = http
        self.schedules = AsyncSchedules(http)

    async def list(self) -> list[m.Workflow]:
        return await self._http.run(c.workflow_list())

    async def get(self, name: str) -> m.Workflow:
        return await self._http.run(c.workflow_get(name))

    async def save(self, spec: m.Workflow | dict[str, Any]) -> m.Workflow:
        try:
            return await self._http.run(c.workflow_create(spec))
        except ConflictError:
            return await self._http.run(c.workflow_update(spec))

    async def delete(self, name: str) -> None:
        await self._http.run(c.workflow_delete(name))

    async def run(
        self, name: str, input: dict[str, Any] | None = None  # noqa: A002
    ) -> m.WorkflowRun:
        return await self._http.run(c.workflow_run(name, input))

    async def runs(
        self,
        *,
        workflow: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> builtins.list[m.WorkflowRun]:
        return await self._http.run(c.run_list(workflow, status, limit))

    async def get_run(self, run_id: str) -> m.WorkflowRun:
        return await self._http.run(c.run_get(run_id))

    async def wait(
        self, run_id: str, *, timeout: float = 600.0, poll_interval: float = 2.0
    ) -> m.WorkflowRun:
        deadline = time.monotonic() + timeout
        while True:
            run = await self.get_run(run_id)
            if run.done:
                return run
            if time.monotonic() >= deadline:
                raise AdbiError(f"workflow run {run_id} still {run.status} after {timeout}s")
            await asyncio.sleep(poll_interval)


class AsyncClient:
    """Asynchronous twin of ``Client``; use ``async with AsyncClient(...) as client``."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = AsyncHTTP(
            base_url,
            api_key,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            transport=transport,
            headers=headers,
        )
        self.extract = AsyncExtract(self._http)
        self.schemas = AsyncSchemas(self._http)
        self.chat = AsyncChat(self._http)
        self.embeddings = AsyncEmbeddings(self._http)
        self.documents = AsyncDocuments(self._http)
        self.security = AsyncSecurity(self._http)
        self.workflows = AsyncWorkflows(self._http)

    async def rerank(
        self, *, model: str, query: str, documents: list[str], top_n: int | None = None,
        **kwargs: Any,
    ) -> m.RerankResponse:
        return await self._http.run(c.rerank(model, query, documents, top_n, **kwargs))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
