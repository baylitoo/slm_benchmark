"""Data classes registry and the retention purge engine.

A *data class* is one kind of stored tenant data (extraction results, batch
jobs, agent runs, ...). Each adapter knows how to count, purge, search and
erase its rows for one tenant; the engine applies per-tenant rules
(``keep_days`` / legal hold) to them. Adapters for stores that live in
optional modules are imported lazily and skipped when absent.
"""

from __future__ import annotations

import copy
import datetime as dt
import importlib
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from sqlalchemy import delete, func, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session

from docie_bench.platform.security import retention_store as store
from docie_bench.storage.db import ExtractionAudit, ReviewTask, isoformat, session_scope
from docie_bench.studio.models import (
    AgentRunRecord,
    BatchItem,
    BatchRun,
    EvaluationResultRecord,
    ExtractionRunResult,
    StudioRun,
    StudioRunArtifact,
    UsageRecord,
)

logger = logging.getLogger("docie_bench.platform.security.retention")

ERASED = "[ERASED]"
REVIEW_TASKS = "review_tasks"
MAX_REFS_PER_CLASS = 5000
_CHUNK = 500

EraseAction = Literal["delete", "redact", "none"]


class Matcher(Protocol):
    def match_paths(self, value: Any, path: str) -> list[str]: ...


@dataclass(frozen=True)
class Finding:
    """One matched row: an opaque reference and the field paths that matched."""

    ref: str
    fields: list[str]


class DataClass(Protocol):
    name: str
    description: str
    erase_action: EraseAction

    def available(self, session: Session) -> bool: ...

    def count(
        self, session: Session, tenant: str, older_than: dt.datetime | None
    ) -> tuple[int, dt.datetime | None]: ...

    def purge(
        self, session: Session, tenant: str, older_than: dt.datetime, dry_run: bool
    ) -> int: ...

    def find_subject(self, session: Session, tenant: str, matcher: Matcher) -> list[Finding]: ...

    def erase_subject(self, session: Session, tenant: str, findings: Sequence[Finding]) -> int: ...


# --------------------------------------------------------------- path helpers


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unescape(part: str) -> str:
    return part.replace("~1", "/").replace("~0", "~")


def walk_scalars(value: Any, path: str) -> Iterator[tuple[str, str]]:
    """Every scalar leaf as ``(json-pointer-ish path, text)``."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from walk_scalars(item, f"{path}/{_escape(str(key))}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from walk_scalars(item, f"{path}/{index}")
    elif value is None or isinstance(value, bool):
        return
    else:
        yield path, str(value)


def _redact_path(value: Any, parts: list[str]) -> Any:
    if not parts:
        return ERASED
    head, rest = _unescape(parts[0]), parts[1:]
    if isinstance(value, dict) and head in value:
        value[head] = _redact_path(value[head], rest)
    elif isinstance(value, list) and head.isdigit() and int(head) < len(value):
        value[int(head)] = _redact_path(value[int(head)], rest)
    return value


def redact_fields(row: Any, paths: Sequence[str]) -> None:
    """Overwrite each matched path on an ORM row with ``[ERASED]``."""
    by_attr: dict[str, list[list[str]]] = {}
    for path in paths:
        attr, *parts = path.split("/")
        by_attr.setdefault(attr, []).append(parts)
    for attr, part_lists in by_attr.items():
        current = getattr(row, attr, None)
        if current is None:
            continue
        if any(not parts for parts in part_lists) or not isinstance(current, (dict, list)):
            setattr(row, attr, ERASED)
            continue
        updated = copy.deepcopy(current)
        for parts in part_lists:
            updated = _redact_path(updated, parts)
        setattr(row, attr, updated)


def _chunks(items: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), _CHUNK):
        yield items[start : start + _CHUNK]


# --------------------------------------------------------------- blob helpers


def _referenced_relkeys(session: Session, candidates: set[str]) -> set[str]:
    """Which of ``candidates`` a surviving row (any tenant) still points at."""
    if not candidates:
        return set()
    keys = list(candidates)
    referenced: set[str] = set()
    for chunk in _chunks(keys):
        referenced.update(
            session.scalars(
                select(StudioRunArtifact.relkey).where(StudioRunArtifact.relkey.in_(chunk))
            )
        )
        referenced.update(
            k
            for k in session.scalars(
                select(BatchItem.input_relkey).where(BatchItem.input_relkey.in_(chunk))
            )
            if k
        )
    for artifacts in session.scalars(
        select(BatchRun.artifacts_json).where(BatchRun.artifacts_json.is_not(None))
    ):
        for artifact in artifacts or []:
            relkey = artifact.get("relkey") if isinstance(artifact, dict) else None
            if relkey in candidates:
                referenced.add(str(relkey))
    return referenced


def drop_blobs(session: Session, relkeys: set[str]) -> None:
    """Queue blobs for deletion once this session's row deletes commit."""
    pending_blobs(session).update(k for k in relkeys if k)


def pending_blobs(session: Session) -> set[str]:
    pending: set[str] = session.info.setdefault("retention_blobs", set())
    return pending


def reap_blobs(relkeys: set[str]) -> int:
    """After commit: delete the queued blobs no surviving row references
    (content-addressed, so shared across runs and tenants)."""
    if not relkeys:
        return 0
    with session_scope() as session:
        if session is None:
            return 0
        orphans = relkeys - _referenced_relkeys(session, relkeys)
    if not orphans:
        return 0
    from docie_bench.studio.store import default_blob_store

    blobs = default_blob_store()
    return sum(1 for relkey in orphans if blobs.delete(relkey))


def _artifact_relkeys(artifacts: Any) -> set[str]:
    return {
        str(a["relkey"])
        for a in artifacts or []
        if isinstance(a, dict) and a.get("relkey")
    }


# ------------------------------------------------------------ generic adapter


@dataclass(frozen=True)
class TableSpec:
    """One table of a data class, scoped to a tenant through ``tenant``."""

    key: str
    model: Any
    pk: Any
    tenant: Any
    time: Any
    fields: tuple[str, ...] = ()
    joins: tuple[tuple[Any, Any, bool], ...] = ()
    purge: bool = True
    erase: EraseAction = "delete"


@dataclass
class SqlDataClass:
    """A data class backed by one or more SQL tables."""

    name: str
    description: str
    specs: tuple[TableSpec, ...]
    erase_action: EraseAction = "delete"
    tables: tuple[str, ...] = field(default=())

    # -- hooks -------------------------------------------------------------

    def before_delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        return None

    def after_redact(self, session: Session, spec: TableSpec, rows: Sequence[Any]) -> None:
        return None

    def extra_scalars(self, row: Any) -> Iterator[tuple[str, Any]]:
        return iter(())

    def purge_scope(self, spec: TableSpec, statement: Any) -> Any:
        return statement

    # -- plumbing ----------------------------------------------------------

    def available(self, session: Session) -> bool:
        names = self.tables or tuple(spec.model.__tablename__ for spec in self.specs)
        inspector = sa_inspect(session.get_bind())
        return all(inspector.has_table(n) for n in names)

    def _scoped(self, statement: Any, spec: TableSpec, tenant: str) -> Any:
        for target, onclause, outer in spec.joins:
            statement = statement.join(target, onclause, isouter=outer)
        return statement.where(spec.tenant == tenant)

    def _delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        for chunk in _chunks(list(pks)):
            self.before_delete(session, spec, chunk)
            session.execute(delete(spec.model).where(spec.pk.in_(chunk)))

    def count(
        self, session: Session, tenant: str, older_than: dt.datetime | None
    ) -> tuple[int, dt.datetime | None]:
        total, oldest = 0, None
        for spec in self.specs:
            if not spec.purge:
                continue
            statement = self._scoped(
                select(func.count(spec.pk), func.min(spec.time)).select_from(spec.model),
                spec,
                tenant,
            )
            if older_than is not None:
                statement = self.purge_scope(spec, statement.where(spec.time < older_than))
            n, first = session.execute(statement).one()
            total += int(n or 0)
            first = store.aware(first) if isinstance(first, dt.datetime) else None
            if first is not None and (oldest is None or first < oldest):
                oldest = first
        return total, oldest

    def purge(
        self, session: Session, tenant: str, older_than: dt.datetime, dry_run: bool
    ) -> int:
        purged = 0
        for spec in self.specs:
            if not spec.purge:
                continue
            statement = self._scoped(select(spec.pk).select_from(spec.model), spec, tenant)
            statement = self.purge_scope(spec, statement.where(spec.time < older_than))
            pks = list(session.scalars(statement))
            purged += len(pks)
            if pks and not dry_run:
                self._delete(session, spec, pks)
        return purged

    def find_subject(self, session: Session, tenant: str, matcher: Matcher) -> list[Finding]:
        findings: list[Finding] = []
        for spec in self.specs:
            if not spec.fields and spec.erase == "none":
                continue
            statement = self._scoped(select(spec.model), spec, tenant).order_by(spec.pk)
            for row in session.scalars(statement.execution_options(yield_per=_CHUNK)):
                paths: list[str] = []
                for attr in spec.fields:
                    paths.extend(matcher.match_paths(getattr(row, attr, None), attr))
                for path, value in self.extra_scalars(row):
                    paths.extend(matcher.match_paths(value, path))
                if paths:
                    pk = getattr(row, spec.pk.key)
                    findings.append(Finding(ref=f"{spec.key}:{pk}", fields=sorted(set(paths))))
                    if len(findings) >= MAX_REFS_PER_CLASS:
                        return findings
        return findings

    def erase_subject(self, session: Session, tenant: str, findings: Sequence[Finding]) -> int:
        erased = 0
        for spec in self.specs:
            prefix = f"{spec.key}:"
            mine = {f.ref[len(prefix) :]: f for f in findings if f.ref.startswith(prefix)}
            if not mine:
                continue
            # Re-scope by tenant: a stored ref is never trusted on its own.
            pk_type = spec.pk.type.python_type
            wanted = [pk_type(k) for k in mine]
            rows: list[Any] = []
            for chunk in _chunks(wanted):
                statement = self._scoped(select(spec.model), spec, tenant)
                rows.extend(session.scalars(statement.where(spec.pk.in_(chunk))))
            if spec.erase == "delete":
                self._delete(session, spec, [getattr(r, spec.pk.key) for r in rows])
            elif spec.erase == "redact":
                for row in rows:
                    redact_fields(row, mine[str(getattr(row, spec.pk.key))].fields)
                self.after_redact(session, spec, rows)
            erased += len(rows)
        return erased


# ------------------------------------------------------------------ adapters


class BatchesClass(SqlDataClass):
    def before_delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        relkeys: set[str] = {
            k
            for k in session.scalars(
                select(BatchItem.input_relkey).where(BatchItem.run_event_id.in_(pks))
            )
            if k
        }
        for artifacts in session.scalars(
            select(BatchRun.artifacts_json).where(BatchRun.event_id.in_(pks))
        ):
            relkeys |= _artifact_relkeys(artifacts)
        session.execute(delete(BatchItem).where(BatchItem.run_event_id.in_(pks)))
        session.execute(delete(BatchRun).where(BatchRun.event_id.in_(pks)))
        drop_blobs(session, relkeys)

    def after_redact(self, session: Session, spec: TableSpec, rows: Sequence[Any]) -> None:
        # The input document and the batch's results files still hold the
        # subject's data in a form we cannot redact, so they go.
        relkeys: set[str] = set()
        runs: set[str] = set()
        for row in rows:
            if isinstance(row, BatchItem):
                if row.input_relkey:
                    relkeys.add(row.input_relkey)
                    row.input_relkey = None
                runs.add(row.run_event_id)
            elif isinstance(row, BatchRun):
                runs.add(row.event_id)
        for run in session.scalars(select(BatchRun).where(BatchRun.event_id.in_(list(runs)))):
            relkeys |= _artifact_relkeys(run.artifacts_json)
            run.artifacts_json = None
        drop_blobs(session, relkeys)


def _delete_review_tasks(session: Session, source_ids: Sequence[str]) -> None:
    for chunk in _chunks(list(source_ids)):
        for task in session.scalars(
            select(ReviewTask).where(ReviewTask.source_request_id.in_(chunk))
        ):
            session.delete(task)
    session.flush()


class ReviewSourceClass(SqlDataClass):
    """Rows a review task is attributed through (extraction audit rows, agent
    runs). A purge keeps the ones a task still references, so the task never
    loses its tenant -- the review_tasks rule governs them. An erasure takes
    the linked task with the row."""

    # Preview only: sources of tasks an earlier class in the same run purges.
    freed_sources: tuple[str, ...] = ()

    def _link(self, spec: TableSpec) -> Any:
        if spec.model is ExtractionAudit:
            return ExtractionAudit.request_id
        if spec.model is AgentRunRecord:
            return AgentRunRecord.id
        return None

    def purge_scope(self, spec: TableSpec, statement: Any) -> Any:
        link = self._link(spec)
        if link is None:
            return statement
        referenced = select(ReviewTask.source_request_id)
        if self.freed_sources:
            referenced = referenced.where(
                ReviewTask.source_request_id.not_in(self.freed_sources)
            )
        return statement.where(link.not_in(referenced))

    def erase_subject(self, session: Session, tenant: str, findings: Sequence[Finding]) -> int:
        """With review tasks under legal hold, a row a task is raised for is
        kept (counted in ``session.info["retention_held_rows"]``)."""
        if REVIEW_TASKS not in session.info.get("retention_holds", ()):
            return super().erase_subject(session, tenant, findings)
        held: set[str] = set()
        for spec in self.specs:
            link = self._link(spec)
            prefix = f"{spec.key}:"
            wanted = [f.ref[len(prefix) :] for f in findings if f.ref.startswith(prefix)]
            if link is None or not wanted:
                continue
            pk_type = spec.pk.type.python_type
            for chunk in _chunks([pk_type(k) for k in wanted]):
                statement = select(spec.pk).where(
                    spec.pk.in_(chunk), link.in_(select(ReviewTask.source_request_id))
                )
                held.update(f"{prefix}{pk}" for pk in session.scalars(statement))
        session.info["retention_held_rows"] = len(held)
        return super().erase_subject(session, tenant, [f for f in findings if f.ref not in held])

    def before_delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        link = self._link(spec)
        if link is None:
            return
        sources = list(session.scalars(select(link).where(spec.pk.in_(pks))))
        _delete_review_tasks(session, sources)
        if spec.model is AgentRunRecord:
            session.execute(
                delete(EvaluationResultRecord).where(EvaluationResultRecord.run_id.in_(pks))
            )



class ArtifactsClass(SqlDataClass):
    def before_delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        relkeys = set(
            session.scalars(
                select(StudioRunArtifact.relkey).where(StudioRunArtifact.run_event_id.in_(pks))
            )
        )
        session.execute(delete(StudioRunArtifact).where(StudioRunArtifact.run_event_id.in_(pks)))
        session.execute(delete(StudioRun).where(StudioRun.event_id.in_(pks)))
        drop_blobs(session, relkeys)


class ReviewTasksClass(SqlDataClass):
    """Review tasks carry no tenant; they are attributed through the
    extraction audit row or agent run they were raised for. Tasks neither
    can attribute are never touched by a tenant's purge or erasure."""

    purged_sources: tuple[str, ...] = ()

    def purge(
        self, session: Session, tenant: str, older_than: dt.datetime, dry_run: bool
    ) -> int:
        spec = self.specs[0]
        statement = self._scoped(
            select(ReviewTask.source_request_id).select_from(ReviewTask), spec, tenant
        )
        self.purged_sources = tuple(session.scalars(statement.where(spec.time < older_than)))
        return super().purge(session, tenant, older_than, dry_run)

    def extra_scalars(self, row: Any) -> Iterator[tuple[str, Any]]:
        for correction in row.corrections:
            yield f"corrections/{correction.id}", {
                "corrections": correction.corrections_json,
                "corrected": correction.corrected_prediction_json,
                "comment": correction.comment,
            }
        if row.evidence is not None:
            yield "evidence", row.evidence.ocr_blocks_json

    def _delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        # ORM delete so corrections, events and evidence cascade.
        for chunk in _chunks(list(pks)):
            for task in session.scalars(select(ReviewTask).where(ReviewTask.id.in_(chunk))):
                session.delete(task)
        session.flush()


def _review_spec() -> TableSpec:
    return TableSpec(
        key="review",
        model=ReviewTask,
        pk=ReviewTask.id,
        tenant=func.coalesce(ExtractionAudit.tenant_id, AgentRunRecord.tenant_id),
        time=ReviewTask.created_at,
        fields=(
            "original_prediction_json",
            "latest_prediction_json",
            "metadata_json",
            "decision_comment",
        ),
        joins=(
            (ExtractionAudit, ExtractionAudit.request_id == ReviewTask.source_request_id, True),
            (AgentRunRecord, AgentRunRecord.id == ReviewTask.source_request_id, True),
        ),
        # Corrections/evidence hits are erased by deleting the whole task.
        erase="delete",
    )


def _base_classes() -> list[DataClass]:
    return [
        ReviewTasksClass(
            name=REVIEW_TASKS,
            description="Human review tasks, their corrections and OCR evidence.",
            specs=(_review_spec(),),
            tables=("review_task", "extraction_audit", "agent_runs"),
        ),
        ReviewSourceClass(
            name="extraction_results",
            description="Extraction outputs and the extraction audit log.",
            specs=(
                TableSpec(
                    key="result",
                    model=ExtractionRunResult,
                    pk=ExtractionRunResult.event_id,
                    tenant=ExtractionRunResult.tenant_id,
                    time=ExtractionRunResult.created_at,
                    fields=("output_json", "error_text"),
                ),
                TableSpec(
                    key="audit",
                    model=ExtractionAudit,
                    pk=ExtractionAudit.id,
                    tenant=ExtractionAudit.tenant_id,
                    time=ExtractionAudit.created_at,
                    fields=("result_json", "warnings_json", "errors_text"),
                ),
            ),
        ),
        BatchesClass(
            name="batches",
            description="Batch extraction jobs, their items, input documents and result files.",
            erase_action="redact",
            specs=(
                TableSpec(
                    key="batch",
                    model=BatchRun,
                    pk=BatchRun.event_id,
                    tenant=BatchRun.tenant_id,
                    time=BatchRun.created_at,
                    fields=("name", "error_text", "selectors_json"),
                    erase="redact",
                ),
                TableSpec(
                    key="item",
                    model=BatchItem,
                    pk=BatchItem.id,
                    tenant=BatchRun.tenant_id,
                    time=BatchRun.created_at,
                    fields=("filename", "result_json", "error_text"),
                    joins=((BatchRun, BatchRun.event_id == BatchItem.run_event_id, False),),
                    purge=False,
                    erase="redact",
                ),
            ),
        ),
        ReviewSourceClass(
            name="agent_runs",
            description="Captured agent conversations and their evaluator verdicts.",
            specs=(
                TableSpec(
                    key="run",
                    model=AgentRunRecord,
                    pk=AgentRunRecord.id,
                    tenant=AgentRunRecord.tenant_id,
                    time=AgentRunRecord.created_at,
                    fields=("messages_json", "output_text", "tool_calls_json"),
                ),
            ),
        ),
        SqlDataClass(
            name="usage_records",
            description="Per-request usage ledger (tokens, latency, tool calls).",
            specs=(
                TableSpec(
                    key="usage",
                    model=UsageRecord,
                    pk=UsageRecord.id,
                    tenant=UsageRecord.tenant_id,
                    time=UsageRecord.created_at,
                    fields=("tool_calls_json",),
                ),
            ),
        ),
        ArtifactsClass(
            name="artifacts",
            description="Benchmark runs and their stored artifacts (reports, predictions).",
            specs=(
                TableSpec(
                    key="studio_run",
                    model=StudioRun,
                    pk=StudioRun.event_id,
                    tenant=StudioRun.tenant_id,
                    time=StudioRun.created_at,
                    fields=("dataset", "metrics_json", "error_text"),
                ),
            ),
            tables=("studio_runs", "studio_run_artifacts"),
        ),
    ]


# ------------------------------------------------------ optional (lazy) stores


def _optional(module: str, *names: str) -> list[Any] | None:
    try:
        loaded = importlib.import_module(module)
        return [getattr(loaded, n) for n in names]
    except (ImportError, AttributeError):
        return None


class SearchClass(SqlDataClass):
    _models: tuple[Any, Any] = (None, None)

    def before_delete(self, session: Session, spec: TableSpec, pks: Sequence[Any]) -> None:
        chunk_model, document_model = self._models
        if spec.key == "chunk":
            # A matched chunk takes its whole document with it: a document
            # with holes in its chunk sequence would cite text that is gone.
            doc_ids = list(
                set(
                    session.scalars(
                        select(chunk_model.document_id).where(chunk_model.id.in_(pks))
                    )
                )
            )
            session.execute(delete(chunk_model).where(chunk_model.document_id.in_(doc_ids)))
            session.execute(delete(document_model).where(document_model.id.in_(doc_ids)))
        else:
            session.execute(delete(chunk_model).where(chunk_model.document_id.in_(pks)))


class VaultClass:
    """Anonymization vault: sealed, short-lived mappings. Purge-only -- the
    ciphertext cannot be searched, and entries expire on their own TTL."""

    name = "anonymization_vault"
    description = "Reversible anonymization mappings (encrypted, short-lived)."
    erase_action: EraseAction = "none"

    def __init__(self, model: Any) -> None:
        self.model = model

    def available(self, session: Session) -> bool:
        return sa_inspect(session.get_bind()).has_table(self.model.__tablename__)

    def count(
        self, session: Session, tenant: str, older_than: dt.datetime | None
    ) -> tuple[int, dt.datetime | None]:
        statement = select(func.count(self.model.token), func.min(self.model.expires_at)).where(
            self.model.tenant_id == tenant
        )
        if older_than is not None:
            statement = statement.where(self.model.expires_at < older_than.timestamp())
        n, first = session.execute(statement).one()
        oldest = dt.datetime.fromtimestamp(first, tz=dt.UTC) if first is not None else None
        return int(n or 0), oldest

    def purge(
        self, session: Session, tenant: str, older_than: dt.datetime, dry_run: bool
    ) -> int:
        where = (self.model.tenant_id == tenant, self.model.expires_at < older_than.timestamp())
        n = int(session.scalar(select(func.count(self.model.token)).where(*where)) or 0)
        if n and not dry_run:
            session.execute(delete(self.model).where(*where))
        return n

    def find_subject(self, session: Session, tenant: str, matcher: Matcher) -> list[Finding]:
        return []

    def erase_subject(self, session: Session, tenant: str, findings: Sequence[Finding]) -> int:
        return 0


def _optional_classes() -> list[DataClass]:
    classes: list[DataClass] = []
    for build in (_workflow_class, _search_class, _audit_class, _vault_class):
        try:
            built = build()
        except Exception:  # noqa: BLE001 - a changed optional store never breaks the rest
            logger.warning("retention: optional data class %s skipped", build.__name__)
            continue
        if built is not None:
            classes.append(built)
    return classes


def _workflow_class() -> DataClass | None:
    found = _optional("docie_bench.platform.workflows.run_store", "WorkflowRunRow")
    if not found:
        return None
    (model,) = found
    return SqlDataClass(
        name="workflow_runs",
        description="Workflow run history with step inputs and outputs.",
        specs=(
            TableSpec(
                key="wfrun",
                model=model,
                pk=model.id,
                tenant=model.tenant_id,
                time=model.created_at,
                fields=("input_json", "steps_json"),
            ),
        ),
    )


def _search_class() -> DataClass | None:
    found = _optional(
        "docie_bench.platform.documents.collections_store",
        "SearchCollection",
        "SearchDocument",
        "SearchChunk",
    )
    if not found:
        return None
    collection, document, chunk = found
    search_class = SearchClass(
        name="search_collections",
        description="Documents and chunks indexed into search collections.",
        specs=(
            TableSpec(
                key="doc",
                model=document,
                pk=document.id,
                tenant=collection.tenant_id,
                time=document.created_at,
                fields=("filename",),
                joins=((collection, collection.id == document.collection_id, False),),
            ),
            TableSpec(
                key="chunk",
                model=chunk,
                pk=chunk.id,
                tenant=collection.tenant_id,
                time=collection.created_at,
                fields=("text", "metadata_json"),
                joins=((collection, collection.id == chunk.collection_id, False),),
                purge=False,
            ),
        ),
        tables=(collection.__tablename__, document.__tablename__, chunk.__tablename__),
    )
    search_class._models = (chunk, document)
    return search_class


def _audit_class() -> DataClass | None:
    found = _optional("docie_bench.platform.security.audit_store", "SecurityAuditEvent")
    if not found:
        return None
    (model,) = found
    return SqlDataClass(
        name="audit_events",
        description="AI Security decision log (counts only, no content).",
        erase_action="none",
        specs=(
            TableSpec(
                key="audit_event",
                model=model,
                pk=model.id,
                tenant=model.tenant_id,
                time=model.created_at,
                erase="none",
            ),
        ),
    )


def _vault_class() -> DataClass | None:
    found = _optional("docie_bench.platform.security.vault", "AnonymizationVaultEntry")
    return VaultClass(found[0]) if found else None


def registry() -> list[DataClass]:
    """Every data class this deployment has, in erasure order."""
    return [*_base_classes(), *_optional_classes()]


def by_name() -> dict[str, DataClass]:
    return {c.name: c for c in registry()}


def searchable(data_class: DataClass) -> bool:
    return data_class.erase_action != "none"


# ------------------------------------------------------------- purge engine


def overview(tenant: str, *, now: dt.datetime | None = None) -> list[dict[str, Any]]:
    """Every data class with its item count, oldest item and the tenant's rule."""
    current = now or store.utcnow()
    with session_scope() as maybe:
        session = store.ready(maybe)
        rules = store.rules_for(session, tenant)
        result = []
        for data_class in registry():
            available = data_class.available(session)
            count, oldest = data_class.count(session, tenant, None) if available else (0, None)
            result.append(
                {
                    "name": data_class.name,
                    "description": data_class.description,
                    "available": available,
                    "searchable": searchable(data_class),
                    "erase_action": data_class.erase_action,
                    "count": count,
                    "oldest_at": isoformat(oldest),
                    "oldest_age_days": (current - oldest).days if oldest else None,
                    "rule": store.rule_view(rules.get(data_class.name)),
                }
            )
        return result


def run_purge(
    tenant: str,
    *,
    dry_run: bool,
    classes: Sequence[str] | None = None,
    now: dt.datetime | None = None,
    actor: str | None = None,
) -> dict[str, Any]:
    """Apply the tenant's rules. Preview and purge are this one code path.

    No rule (or ``keep_days`` None) keeps data forever; a legal hold always
    wins over the rule.
    """
    current = now or store.utcnow()
    wanted = set(classes) if classes else None
    results: list[dict[str, Any]] = []
    # A preview deletes nothing, so it tells later classes which review
    # tasks the run would have removed (and which rows that frees).
    freed: list[str] = []
    for data_class in registry():
        if wanted is not None and data_class.name not in wanted:
            continue
        # One transaction per class: a failure in one never rolls back
        # another's committed purge, and blobs are unlinked only after commit.
        with session_scope() as maybe:
            session = store.ready(maybe)
            rule = store.rules_for(session, tenant).get(data_class.name)
            entry: dict[str, Any] = {
                "name": data_class.name,
                "keep_days": rule.keep_days if rule else None,
                "legal_hold": bool(rule.legal_hold) if rule else False,
                "cutoff": None,
                "eligible": 0,
                "purged": 0,
                "skipped": None,
            }
            if rule is None or rule.keep_days is None:
                entry["skipped"] = "keep_forever"
            elif rule.legal_hold:
                entry["skipped"] = "legal_hold"
            elif not data_class.available(session):
                entry["skipped"] = "unavailable"
            else:
                cutoff = current - dt.timedelta(days=rule.keep_days)
                entry["cutoff"] = isoformat(cutoff)
                if isinstance(data_class, ReviewSourceClass):
                    data_class.freed_sources = tuple(freed) if dry_run else ()
                eligible = data_class.purge(session, tenant, cutoff, True)
                if dry_run and isinstance(data_class, ReviewTasksClass):
                    freed.extend(data_class.purged_sources)
                entry["eligible"] = eligible
                if not dry_run and eligible:
                    entry["purged"] = data_class.purge(session, tenant, cutoff, False)
                if not dry_run:
                    rule.last_purged_at = current
                    rule.last_purged_count = entry["purged"]
            blobs = set(pending_blobs(session))
        reap_blobs(blobs)
        results.append(entry)
    summary = {
        "tenant_id": tenant,
        "dry_run": dry_run,
        "at": isoformat(current),
        "classes": results,
        "total_eligible": sum(r["eligible"] for r in results),
        "total_purged": sum(r["purged"] for r in results),
    }
    if not dry_run:
        logger.info(
            "retention purge tenant=%s purged=%d by=%s", tenant, summary["total_purged"], actor
        )
        record_audit(
            action="retention.purge",
            verdict="allowed",
            tenant_id=tenant,
            counts={r["name"]: r["purged"] for r in results if r["purged"]},
        )
    return summary


def run_scheduled_purge(now: dt.datetime | None = None) -> dict[str, Any]:
    """The daily sweep: every tenant that has a finite, unheld rule."""
    with session_scope() as maybe:
        if maybe is None:
            return {"tenants": 0, "purged": 0, "skipped": "no_database"}
        tenants = store.scheduled_tenants(store.ready(maybe))
    purged = 0
    for tenant in tenants:
        try:
            purged += run_purge(tenant, dry_run=False, now=now, actor="schedule")["total_purged"]
        except Exception:  # noqa: BLE001 - one tenant's failure must not stop the sweep
            logger.exception("retention purge failed for tenant=%s", tenant)
    return {"tenants": len(tenants), "purged": purged}


def record_audit(
    *,
    action: str,
    verdict: str,
    tenant_id: str,
    counts: dict[str, int],
    request_id: str | None = None,
) -> bool:
    """Write a security audit event when the audit store is installed."""
    found = _optional("docie_bench.platform.security.audit_store", "record_event")
    if not found:
        return False
    try:
        return bool(
            found[0](
                action=action,
                verdict=verdict,
                tenant_id=tenant_id,
                # The audit log keys counts by UPPER_CASE type.
                entity_counts={k.upper(): v for k, v in counts.items()},
                request_id=request_id,
            )
        )
    except Exception:  # noqa: BLE001 - the audit trail never fails the operation
        logger.warning("retention: audit event not recorded")
        return False


__all__ = [
    "ERASED",
    "DataClass",
    "Finding",
    "Matcher",
    "SqlDataClass",
    "TableSpec",
    "by_name",
    "drop_blobs",
    "pending_blobs",
    "reap_blobs",
    "overview",
    "record_audit",
    "redact_fields",
    "registry",
    "run_purge",
    "run_scheduled_purge",
    "searchable",
    "walk_scalars",
]
