"""Batch jobs over many documents under /v1/documents/batches."""

from __future__ import annotations

import json
import logging
import os
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import quote

import inngest
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from docie_bench.permissions import require
from docie_bench.platform.documents import batch_runner, batch_store
from docie_bench.platform.documents.batch_sources import SourceError, list_objects
from docie_bench.security import TenantContext, TenantDependency, read_validated_upload
from docie_bench.settings import get_settings

logger = logging.getLogger("docie_bench.platform.documents.batch")

router = APIRouter(prefix="/v1/documents", tags=["Document Intelligence"])

MAX_FILES = 500
_SOURCE_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".txt"}


class BatchCounts(BaseModel):
    total: int
    pending: int
    running: int
    done: int
    failed: int
    cancelled: int


class BatchJob(BaseModel):
    id: str
    name: str
    operation: str
    params: dict[str, Any]
    source: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    mode: str
    error: str | None
    counts: BatchCounts
    progress: float
    created_at: str | None
    started_at: str | None
    finished_at: str | None


class BatchItem(BaseModel):
    position: int
    filename: str
    size_bytes: int | None
    status: Literal["pending", "running", "done", "failed", "cancelled"]
    attempts: int
    error: str | None
    result_ref: str | None
    output_ref: str | None
    output_name: str | None
    summary: dict[str, Any] | None
    latency_ms: int | None
    updated_at: str | None


class BatchJobList(BaseModel):
    jobs: list[BatchJob]
    total: int


class BatchJobDetail(BatchJob):
    items: list[BatchItem]
    items_total: int
    items_offset: int


class BatchOperation(BaseModel):
    id: str
    label: str
    available: bool
    required: list[str]
    pdf_only: bool


class StartBatchResponse(BaseModel):
    job: BatchJob
    # "inngest": queued as a durable job; "inline": running in the API process.
    mode: Literal["inngest", "inline"]


def _scope(tenant: TenantContext) -> str | None:
    return None if tenant.operator else tenant.tenant_id


def _unavailable(exc: batch_store.BatchJobStoreUnavailableError) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


def _not_found(job_id: str) -> HTTPException:
    return HTTPException(
        status_code=404,
        detail=f"batch {job_id!r} not found",
        headers={"X-Docie-Error": "not_found"},
    )


def _inngest_configured() -> bool:
    forced = os.getenv("DOCIE_DOCUMENT_BATCH_EXECUTION", "").strip().lower()
    if forced in {"inline", "inngest"}:
        return forced == "inngest"
    dev = os.getenv("INNGEST_DEV", "").strip().lower() not in {"", "0", "false", "no"}
    return dev or bool(os.getenv("INNGEST_EVENT_KEY") or os.getenv("INNGEST_BASE_URL"))


async def _dispatch(job_id: str, tenant_id: str, background: BackgroundTasks) -> str:
    if _inngest_configured():
        from docie_bench.inngest.client import inngest_client
        from docie_bench.platform.documents.batch_functions import BATCH_REQUESTED_EVENT

        try:
            await inngest_client.send(
                inngest.Event(
                    name=BATCH_REQUESTED_EVENT, data={"job_id": job_id, "tenant_id": tenant_id}
                )
            )
            return "inngest"
        except Exception as exc:  # noqa: BLE001 - queue down: run here instead
            logger.warning("batch %s: queue unreachable (%s); running inline", job_id, exc)
    background.add_task(batch_runner.run_job, job_id)
    return "inline"


@router.get("/batches/operations", response_model=list[BatchOperation])
def batch_operations() -> list[BatchOperation]:
    """Operations a batch can run, and whether each is mounted on this platform."""
    availability = batch_runner.operation_availability(batch_runner.available_routes())
    return [
        BatchOperation(
            id=op.id,
            label=op.label,
            available=availability[op.id],
            required=list(op.required),
            pdf_only=op.pdf_only,
        )
        for op in batch_runner.OPERATIONS.values()
    ]


async def _stash_uploads(uploads: list[UploadFile]) -> list[dict[str, Any]]:
    from docie_bench.studio.store import default_blob_store

    settings = get_settings()
    blobs = default_blob_store()
    entries = []
    for upload in uploads:
        body, _, _ = await read_validated_upload(
            upload,
            max_bytes=settings.max_upload_bytes,
            allowed_mime_types=settings.allowed_mime_types,
        )
        filename = PurePosixPath(upload.filename or "document").name
        stored = blobs.put(name=filename, content=body)
        entries.append(
            {"filename": filename, "input_relkey": stored.relkey, "size_bytes": len(body)}
        )
    return entries


@router.post(
    "/batches",
    response_model=StartBatchResponse,
    status_code=202,
    dependencies=[require("batch:execute")],
)
async def start_batch(
    tenant: TenantDependency,
    background: BackgroundTasks,
    operation: Annotated[str, Form()],
    files: Annotated[list[UploadFile] | None, File()] = None,
    params: Annotated[str, Form(description="Operation parameters as a JSON object")] = "{}",
    name: Annotated[str | None, Form(max_length=200)] = None,
    source_uri: Annotated[
        str | None, Form(description="s3://bucket/prefix/ instead of uploaded files")
    ] = None,
) -> StartBatchResponse:
    """Start a job: every file goes through ``operation`` with the same ``params``."""
    try:
        parsed = json.loads(params or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"params is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="params must be a JSON object")
    reason = batch_runner.validate_params(operation, parsed)
    if reason:
        raise HTTPException(status_code=422, detail=reason)
    op = batch_runner.OPERATIONS[operation]
    if not batch_runner.operation_availability(batch_runner.available_routes())[operation]:
        raise HTTPException(
            status_code=501,
            detail=f"{op.label} is not available on this platform",
            headers={"X-Docie-Error": "operation_unavailable"},
        )
    uploads = [f for f in files or [] if f.filename]
    if bool(uploads) == bool(source_uri):
        raise HTTPException(
            status_code=422, detail="send files or a source_uri, not both or neither"
        )
    if len(uploads) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"a batch is capped at {MAX_FILES} files")

    if source_uri:
        try:
            entries = list_objects(source_uri, suffixes=_SOURCE_SUFFIXES, limit=MAX_FILES)
        except SourceError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    else:
        entries = await _stash_uploads(uploads)
    if op.pdf_only and any(PurePosixPath(e["filename"]).suffix.lower() != ".pdf" for e in entries):
        raise HTTPException(status_code=422, detail=f"{op.label} works on PDF files only")

    try:
        job = batch_store.create_job(
            tenant_id=tenant.tenant_id,
            name=(name or "").strip() or f"{op.label}: {len(entries)} files",
            operation=operation,
            params=parsed,
            source=source_uri or "upload",
            credential=batch_runner.credential_for(tenant),
            mode="inngest" if _inngest_configured() else "inline",
            files=entries,
        )
    except batch_store.BatchJobStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
    mode = await _dispatch(job["id"], tenant.tenant_id, background)
    return StartBatchResponse(job=BatchJob(**{**job, "mode": mode}), mode=mode)  # type: ignore[arg-type]


@router.get("/batches", response_model=BatchJobList)
def list_batches(
    tenant: TenantDependency,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> BatchJobList:
    try:
        jobs, total = batch_store.list_jobs(tenant_id=_scope(tenant), limit=limit, offset=offset)
    except batch_store.BatchJobStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
    return BatchJobList(jobs=[BatchJob(**j) for j in jobs], total=total)


def _owned_job(job_id: str, tenant: TenantContext) -> dict[str, Any]:
    try:
        job = batch_store.get_job(job_id, tenant_id=_scope(tenant))
    except batch_store.BatchJobStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
    if job is None:
        raise _not_found(job_id)
    return job


@router.get("/batches/{job_id}", response_model=BatchJobDetail)
def get_batch(
    job_id: str,
    tenant: TenantDependency,
    status: Literal["pending", "running", "done", "failed", "cancelled"] | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
) -> BatchJobDetail:
    """One job with a page of its files (filter by ``status``)."""
    job = _owned_job(job_id, tenant)
    items, total = batch_store.list_items(job_id, status=status, offset=offset, limit=limit)
    return BatchJobDetail(
        **job, items=[BatchItem(**i) for i in items], items_total=total, items_offset=offset
    )


@router.post(
    "/batches/{job_id}/cancel",
    response_model=BatchJob,
    dependencies=[require("batch:write")],
)
def cancel_batch(job_id: str, tenant: TenantDependency) -> BatchJob:
    """Stop a job: files not started yet are cancelled, running ones finish."""
    try:
        job = batch_store.cancel_job(job_id, tenant_id=_scope(tenant))
    except batch_store.BatchJobStoreUnavailableError as exc:
        raise _unavailable(exc) from exc
    if job is None:
        raise _not_found(job_id)
    return BatchJob(**job)


@router.post(
    "/batches/{job_id}/retry-failed",
    response_model=StartBatchResponse,
    dependencies=[require("batch:execute")],
)
async def retry_failed(
    job_id: str, tenant: TenantDependency, background: BackgroundTasks
) -> StartBatchResponse:
    """Run the failed and cancelled files of a finished job again, in the same job."""
    job = _owned_job(job_id, tenant)
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="the job is still running")
    if (job.get("counts") or {}).get("running"):
        # A cancel leaves started files finishing; their runner still owns them.
        raise HTTPException(status_code=409, detail="files of the cancelled run are still running")
    after, reset = batch_store.reset_failed(job_id, tenant_id=_scope(tenant))
    if not reset or after is None:
        raise HTTPException(status_code=409, detail="the job has no failed files to retry")
    mode = await _dispatch(job_id, after["tenant_id"], background)
    return StartBatchResponse(job=BatchJob(**after), mode=mode)  # type: ignore[arg-type]


_MEDIA = {"jsonl": "application/x-ndjson", "csv": "text/csv", "zip": "application/zip"}


@router.get("/batches/{job_id}/results")
def batch_results(
    job_id: str,
    tenant: TenantDependency,
    format: Literal["jsonl", "csv", "zip"] = "jsonl",  # noqa: A002
) -> Response:
    """Every file's outcome as JSONL, flattened CSV, or a ZIP with produced files."""
    job = _owned_job(job_id, tenant)
    exporter = {
        "jsonl": batch_runner.export_jsonl,
        "csv": batch_runner.export_csv,
        "zip": batch_runner.export_zip,
    }[format]
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in job["name"])[:80] or job_id
    # Header values are latin-1: an ASCII fallback plus the RFC 5987 UTF-8 name.
    ascii_name = name.encode("ascii", "replace").decode().replace("?", "_")
    disposition = (
        f'attachment; filename="{ascii_name}.{format}"; '
        f"filename*=UTF-8''{quote(name)}.{format}"
    )
    return Response(
        content=exporter(job_id),
        media_type=_MEDIA[format],
        headers={"Content-Disposition": disposition},
    )
