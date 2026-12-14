from __future__ import annotations

import copy
import datetime as dt
import json
import logging
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.orm.exc import StaleDataError

from docie_bench.schemas.common import OCRBlock
from docie_bench.schemas.review import (
    AnnotationExportView,
    FieldCorrection,
    ReviewCorrectionView,
    ReviewEventView,
    ReviewEvidenceView,
    ReviewMetricsView,
    ReviewReason,
    ReviewStatus,
    ReviewTaskCreate,
    ReviewTaskView,
)
from docie_bench.settings import get_settings
from docie_bench.storage.db import (
    ReviewCorrection,
    ReviewEvent,
    ReviewEvidence,
    ReviewTask,
    session_scope,
)

logger = logging.getLogger("docie_bench.review")


class ReviewError(RuntimeError):
    pass


class ReviewNotFoundError(ReviewError):
    pass


class ReviewConflictError(ReviewError):
    pass


class ReviewValidationError(ReviewError):
    pass


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _as_utc(value: dt.datetime) -> dt.datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=dt.UTC)


def _confidence_values(obj: Any) -> list[float]:
    if isinstance(obj, list):
        return [value for item in obj for value in _confidence_values(item)]
    if not isinstance(obj, dict):
        return []
    values: list[float] = []
    confidence = obj.get("confidence")
    if isinstance(confidence, (int, float)):
        values.append(float(confidence))
    for value in obj.values():
        values.extend(_confidence_values(value))
    return values


def _evidence_counts(obj: Any) -> tuple[int, int]:
    if isinstance(obj, list):
        counts = [_evidence_counts(item) for item in obj]
        return sum(item[0] for item in counts), sum(item[1] for item in counts)
    if not isinstance(obj, dict):
        return 0, 0
    if obj.get("value") is not None or obj.get("amount") is not None:
        return 1, int(bool(obj.get("evidence_ids")))
    counts = [_evidence_counts(value) for value in obj.values()]
    return sum(item[0] for item in counts), sum(item[1] for item in counts)


def score_review_candidate(
    payload: ReviewTaskCreate,
    *,
    confidence_threshold: float = 0.7,
    evidence_threshold: float = 0.8,
) -> tuple[float, list[ReviewReason]]:
    reasons: list[ReviewReason] = []
    if not payload.validation_valid:
        reasons.append(
            ReviewReason(code="invalid", score=1.0, detail="Extraction failed validation")
        )

    confidences = _confidence_values(payload.original_prediction)
    if confidences:
        mean_confidence = sum(confidences) / len(confidences)
        if mean_confidence < confidence_threshold:
            uncertainty = 1.0 - mean_confidence
            reasons.append(
                ReviewReason(
                    code="low_confidence",
                    score=uncertainty,
                    detail=(
                        f"Mean field confidence {mean_confidence:.3f} "
                        f"is below {confidence_threshold:.3f}"
                    ),
                )
            )

    evidence_total, evidence_grounded = _evidence_counts(payload.original_prediction)
    if evidence_total:
        coverage = evidence_grounded / evidence_total
        if coverage < evidence_threshold:
            reasons.append(
                ReviewReason(
                    code="weak_evidence",
                    score=1.0 - coverage,
                    detail=f"Evidence coverage {coverage:.3f} is below {evidence_threshold:.3f}",
                )
            )

    if payload.validation_warnings:
        # Schema-valid but arithmetically inconsistent (subtotal+vat != total_ttc,
        # a line's quantity*unit_price != line_total, ...) -- the extraction
        # passes validation_valid, so without this it would only reach the
        # queue by coincidence of another signal, and a reviewer who did see it
        # would have no idea why. detail carries the first (enriched, values-
        # included) warning so the reason itself is diagnostic.
        reasons.append(
            ReviewReason(
                code="arithmetic_mismatch",
                score=1.0,
                detail=(
                    f"{len(payload.validation_warnings)} arithmetic reconciliation "
                    f"warning(s): {payload.validation_warnings[0]}"
                ),
            )
        )
    routing = payload.routing or {}
    attempts = int(routing.get("attempts") or 0)
    if attempts > 1 or routing.get("budget_exhausted"):
        # The document already consumed the routing policy's escalation ladder.
        # Terminal failure (budget gone / nothing accepted) is a certain review;
        # an accepted-after-escalation doc is a moderate signal -- the cheap
        # stage's answer was rejected by the policy's own rules, so the strong
        # stage's answer deserves a human eye more than a first-try accept.
        exhausted = bool(routing.get("budget_exhausted")) or (
            routing.get("terminal_decision") not in (None, "accept")
        )
        policy = routing.get("policy") or "policy"
        reasons.append(
            ReviewReason(
                code="routing_escalated",
                score=1.0 if exhausted else 0.5,
                detail=(
                    f"Routing policy {policy!r}: {attempts} attempt(s), "
                    f"terminal={routing.get('terminal_decision')}"
                    + (", budget exhausted" if routing.get("budget_exhausted") else "")
                ),
            )
        )

    if payload.disagreement_score:
        reasons.append(
            ReviewReason(
                code="model_disagreement",
                score=payload.disagreement_score,
                detail=f"Model disagreement score is {payload.disagreement_score:.3f}",
            )
        )
    if payload.expected_learning_value:
        reasons.append(
            ReviewReason(
                code="learning_value",
                score=payload.expected_learning_value,
                detail=f"Expected learning value is {payload.expected_learning_value:.3f}",
            )
        )

    # Additive scoring makes multi-signal tasks rise while retaining a readable breakdown.
    weights = {
        "invalid": 40.0,
        "low_confidence": 25.0,
        "weak_evidence": 20.0,
        "arithmetic_mismatch": 20.0,
        "model_disagreement": 30.0,
        "learning_value": 15.0,
        "routing_escalated": 25.0,
    }
    priority = sum(weights[reason.code] * reason.score for reason in reasons)
    return round(priority, 4), reasons


def _require_session(session: Session | None) -> Session:
    if session is None:
        raise ReviewValidationError("Review workflow requires DATABASE_URL")
    return session


def _flush(session: Session) -> None:
    try:
        session.flush()
    except (IntegrityError, StaleDataError) as exc:
        raise ReviewConflictError("Review task changed concurrently; reload it and retry") from exc


def _event(
    task: ReviewTask,
    event_type: str,
    *,
    actor_id: str | None = None,
    from_status: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    task.events.append(
        ReviewEvent(
            event_type=event_type,
            actor_id=actor_id,
            from_status=from_status,
            to_status=task.status,
            task_version=task.version,
            details_json=details or {},
        )
    )


def _query_task(session: Session, task_id: int) -> ReviewTask:
    task = session.scalar(
        select(ReviewTask)
        .where(ReviewTask.id == task_id)
        .options(
            selectinload(ReviewTask.corrections),
            selectinload(ReviewTask.events),
            selectinload(ReviewTask.evidence),
        )
    )
    if task is None:
        raise ReviewNotFoundError(f"Review task {task_id} not found")
    return task


def _expire_task_claim(task: ReviewTask, now: dt.datetime) -> bool:
    if (
        task.status == ReviewStatus.CLAIMED
        and task.claim_expires_at is not None
        and _as_utc(task.claim_expires_at) <= now
    ):
        previous_reviewer = task.claimed_by
        task.status = ReviewStatus.PENDING
        task.claimed_by = None
        task.claim_expires_at = None
        task.version += 1
        task.updated_at = now
        _event(
            task,
            "claim_expired",
            from_status=ReviewStatus.CLAIMED,
            details={"previous_reviewer": previous_reviewer},
        )
        return True
    return False


def _assert_version(task: ReviewTask, expected_version: int) -> None:
    if task.version != expected_version:
        raise ReviewConflictError(
            f"Review task {task.id} changed: expected version {expected_version}, "
            f"current version {task.version}"
        )


def _assert_claim_owner(task: ReviewTask, reviewer_id: str) -> None:
    if task.status != ReviewStatus.CLAIMED or task.claimed_by != reviewer_id:
        raise ReviewConflictError(f"Review task {task.id} is not claimed by {reviewer_id!r}")


def _money_value(node: Any) -> Decimal | None:
    if not isinstance(node, dict) or node.get("amount") is None:
        return None
    try:
        return Decimal(str(node["amount"]))
    except InvalidOperation:
        return None


def _suggest_arithmetic_corrections(prediction: dict[str, Any]) -> list[FieldCorrection]:
    """One conservative, well-defined suggestion: when subtotal + vat_amount
    disagrees with total_ttc, trust the two addends over the total.

    This is the documented NuExtract3 failure mode -- amounts are read off the
    page correctly, the model's own addition is wrong -- so recomputing the
    total from its two inputs is a much safer bet than the reverse (deriving
    subtotal or vat FROM a total that may itself be a misread, not a bad
    computation). Deliberately narrow: no line-item suggestions, no touching
    subtotal/vat_amount, no chained edits. Computed fresh from
    latest_prediction on every fetch, never persisted or applied automatically
    -- a reviewer accepts it via the existing POST .../correct, where
    field_path/value already line up with a FieldCorrection.
    """
    subtotal = _money_value(prediction.get("subtotal"))
    vat = _money_value(prediction.get("vat_amount"))
    total = _money_value(prediction.get("total_ttc"))
    if subtotal is None or vat is None or total is None:
        return []
    computed = subtotal + vat
    if abs(computed - total) <= Decimal("0.05"):
        return []
    return [
        FieldCorrection(
            field_path="total_ttc.amount",
            value=str(computed),
            comment=(
                f"Suggested: subtotal ({subtotal}) + vat_amount ({vat}) = {computed}, "
                f"vs the extracted total_ttc ({total})"
            ),
        )
    ]


def _task_view(task: ReviewTask, *, include_history: bool = True) -> ReviewTaskView:
    return ReviewTaskView(
        id=task.id,
        kind=task.kind or "extraction",  # type: ignore[arg-type]
        source_request_id=task.source_request_id,
        schema_name=task.schema_name,
        model_profile=task.model_profile,
        document_hash=task.document_hash,
        status=ReviewStatus(task.status),
        priority=task.priority,
        priority_reasons=[ReviewReason.model_validate(item) for item in task.priority_reasons_json],
        original_prediction=task.original_prediction_json,
        latest_prediction=task.latest_prediction_json,
        validation_errors=task.validation_errors_json,
        # Pre-migration rows have NULL here (the forward migration's ADD COLUMN
        # carries no DB-side default, only new inserts set Python's default=list)
        # -- coalesce so the Pydantic list[str] field never sees None.
        validation_warnings=task.validation_warnings_json or [],
        dynamic_schema=task.dynamic_schema_json,
        metadata=task.metadata_json,
        claimed_by=task.claimed_by,
        claim_expires_at=task.claim_expires_at,
        version=task.version,
        created_at=task.created_at,
        updated_at=task.updated_at,
        decided_at=task.decided_at,
        decided_by=task.decided_by,
        decision_comment=task.decision_comment,
        corrections=[
            ReviewCorrectionView(
                id=correction.id,
                revision=correction.revision,
                reviewer_id=correction.reviewer_id,
                created_at=correction.created_at,
                corrections=correction.corrections_json,
                corrected_prediction=correction.corrected_prediction_json,
                comment=correction.comment,
            )
            for correction in task.corrections
        ]
        if include_history
        else [],
        events=[
            ReviewEventView(
                id=event.id,
                event_type=event.event_type,
                actor_id=event.actor_id,
                from_status=event.from_status,
                to_status=event.to_status,
                task_version=event.task_version,
                created_at=event.created_at,
                details=event.details_json,
            )
            for event in task.events
        ]
        if include_history
        else [],
        suggested_corrections=(
            _suggest_arithmetic_corrections(task.latest_prediction_json)
            if task.schema_name == "invoice"
            and task.status in (ReviewStatus.PENDING, ReviewStatus.CLAIMED)
            else []
        ),
        evidence_available=task.evidence is not None,
    )


def enqueue_review(payload: ReviewTaskCreate, *, force: bool = False) -> ReviewTaskView | None:
    settings = get_settings()
    priority, reasons = score_review_candidate(
        payload,
        confidence_threshold=settings.review_confidence_threshold,
        evidence_threshold=settings.review_evidence_threshold,
    )
    if not reasons and not force:
        return None
    if not reasons:
        reasons = [
            ReviewReason(code="manual", score=0.0, detail="Task was manually forced into the queue")
        ]
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = ReviewTask(
            source_request_id=payload.source_request_id,
            schema_name=payload.schema_name,
            model_profile=payload.model_profile,
            document_hash=payload.document_hash,
            priority=priority,
            priority_reasons_json=[reason.model_dump(mode="json") for reason in reasons],
            original_prediction_json=payload.original_prediction,
            latest_prediction_json=payload.original_prediction,
            validation_errors_json=payload.validation_errors,
            validation_warnings_json=payload.validation_warnings,
            dynamic_schema_json=payload.dynamic_schema,
            metadata_json=payload.metadata,
            status=ReviewStatus.PENDING,
            version=1,
        )
        if payload.ocr_blocks and settings.review_evidence_retention != "disabled":
            task.evidence = ReviewEvidence(
                ocr_blocks_json=[block.model_dump(mode="json") for block in payload.ocr_blocks],
                retention=settings.review_evidence_retention,
            )
        _event(task, "enqueued", details={"force": force})
        session.add(task)
        _flush(session)
        return _task_view(task)


def _strip_verdict_reasons(task: ReviewTask) -> None:
    """Drop the LLM judges' free-text reasons from an agent-run task.

    A reason may quote the conversation, so it may live no longer than the
    run text: it goes when the review is closed, as the run itself does.
    """
    for attr in ("original_prediction_json", "latest_prediction_json"):
        prediction = getattr(task, attr)
        if not isinstance(prediction, dict) or not prediction.get("verdicts"):
            continue
        setattr(
            task,
            attr,
            {
                **prediction,
                "verdicts": [
                    {**v, "reason": None} if isinstance(v, dict) else v
                    for v in prediction["verdicts"]
                ],
            },
        )


def _backfill_agent_review_owners(session: Session) -> None:
    """Agent-run reviews queued before ownership was recorded have no
    ``tenant_id``; take it from the run they review so its tenant keeps
    access. A run that has already expired leaves the review operator-only."""
    from docie_bench.studio.models import AgentRunRecord

    try:
        missing = list(
            session.scalars(
                select(ReviewTask).where(
                    ReviewTask.kind == "agent_run",
                    ReviewTask.metadata_json["tenant_id"].as_string().is_(None),
                )
            )
        )
        run_ids = [t.source_request_id for t in missing if t.source_request_id]
        if not run_ids:
            return
        rows = session.execute(
            select(AgentRunRecord.id, AgentRunRecord.tenant_id).where(
                AgentRunRecord.id.in_(run_ids)
            )
        )
        owners: dict[str, str] = {row[0]: row[1] for row in rows}
    except SQLAlchemyError:
        logger.warning("agent-run review owner backfill skipped", exc_info=True)
        return
    for task in missing:
        owner = owners.get(task.source_request_id)
        if owner:
            task.metadata_json = {**(task.metadata_json or {}), "tenant_id": owner}
    _flush(session)


def review_owner(task_id: int) -> tuple[str, str | None]:
    """A task's kind and, for an agent-run review, the tenant whose run it is."""
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        tenant = (task.metadata_json or {}).get("tenant_id")
        if task.kind == "agent_run" and not isinstance(tenant, str):
            _backfill_agent_review_owners(session)
            tenant = (task.metadata_json or {}).get("tenant_id")
        return task.kind, tenant if isinstance(tenant, str) else None


def enqueue_agent_run_review(
    *,
    run_id: str,
    agent: str,
    tenant_id: str,
    evaluators: list[str],
    reasons: list[str],
    verdicts: list[dict[str, Any]],
) -> ReviewTaskView:
    """Queue an agent run that an evaluator flagged, once per run.

    The task holds the run id and the verdicts, not the conversation: the
    reviewer reads that from ``agent_runs``, which expires on its own
    schedule. The judges' reasons, which may quote the conversation, are
    dropped from the task when the review is closed, so review history never
    extends how long run text is kept. ``tenant_id`` is the run's tenant: a
    client key sees and decides only its own tenant's agent-run reviews.
    A repeat call for the same run (an Inngest retry) returns the existing task.
    """
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        existing = session.scalars(
            select(ReviewTask).where(ReviewTask.source_request_id == run_id)
        ).first()
        if existing is not None:
            if not isinstance((existing.metadata_json or {}).get("tenant_id"), str):
                existing.metadata_json = {**(existing.metadata_json or {}), "tenant_id": tenant_id}
                _flush(session)
            return _task_view(existing)
        prediction = {"run_id": run_id, "agent": agent, "verdicts": verdicts}
        task = ReviewTask(
            kind="agent_run",
            source_request_id=run_id,
            schema_name=agent[:64],
            model_profile=",".join(evaluators)[:128],
            priority=float(len(reasons)),
            priority_reasons_json=[
                ReviewReason(code="evaluator", score=1.0, detail=reason).model_dump(mode="json")
                for reason in reasons
            ],
            original_prediction_json=prediction,
            latest_prediction_json=prediction,
            validation_errors_json=[],
            validation_warnings_json=[],
            metadata_json={"agent": agent, "tenant_id": tenant_id},
            status=ReviewStatus.PENDING,
            version=1,
        )
        _event(task, "enqueued", details={"evaluators": evaluators})
        session.add(task)
        _flush(session)
        return _task_view(task)


AGENT_REVIEW_MAX_AGE = dt.timedelta(days=30)


def expire_undecided_agent_reviews(now: dt.datetime | None = None) -> list[str]:
    """Close agent-run reviews left undecided past ``AGENT_REVIEW_MAX_AGE``.

    A run is kept until its review is decided, so a queue nobody works would
    keep conversation text forever. These tasks become ``expired``, a status
    of their own so nothing reads them as a human verdict. Returns the run ids
    whose text the caller should now delete.
    """
    current = now or _utcnow()
    cutoff = current - AGENT_REVIEW_MAX_AGE
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        tasks = list(
            session.scalars(
                select(ReviewTask)
                .where(
                    ReviewTask.kind == "agent_run",
                    ReviewTask.status.in_((ReviewStatus.PENDING, ReviewStatus.CLAIMED)),
                    ReviewTask.created_at < cutoff,
                )
                .options(selectinload(ReviewTask.events))
            )
        )
        for task in tasks:
            from_status = task.status
            task.status = ReviewStatus.EXPIRED
            task.claimed_by = None
            task.claim_expires_at = None
            task.decided_at = current
            task.decision_comment = "not reviewed within 30 days"
            _strip_verdict_reasons(task)
            task.version += 1
            task.updated_at = current
            _event(task, "expired", from_status=from_status)
        _flush(session)
        return [task.source_request_id for task in tasks]


def list_reviews(
    *,
    status: ReviewStatus | None = None,
    reviewer_id: str | None = None,
    kind: str | None = None,
    limit: int = 100,
    agent_run_tenant: str | None = None,
) -> list[ReviewTaskView]:
    """``agent_run_tenant`` set: agent-run reviews of other tenants are left out."""
    now = _utcnow()
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        expired_tasks = list(
            session.scalars(
                select(ReviewTask)
                .where(
                    ReviewTask.status == ReviewStatus.CLAIMED,
                    ReviewTask.claim_expires_at <= now,
                )
                .options(selectinload(ReviewTask.events))
            )
        )
        for task in expired_tasks:
            _expire_task_claim(task, now)
        _flush(session)

        statement = (
            select(ReviewTask)
            .options(selectinload(ReviewTask.evidence))
            .order_by(ReviewTask.priority.desc(), ReviewTask.created_at)
        )
        if status is not None:
            statement = statement.where(ReviewTask.status == status)
        if reviewer_id is not None:
            statement = statement.where(ReviewTask.claimed_by == reviewer_id)
        if kind is not None:
            statement = statement.where(ReviewTask.kind == kind)
        if agent_run_tenant is not None:
            _backfill_agent_review_owners(session)
            statement = statement.where(
                or_(
                    ReviewTask.kind != "agent_run",
                    ReviewTask.metadata_json["tenant_id"].as_string() == agent_run_tenant,
                )
            )
        tasks = list(session.scalars(statement.limit(limit)))
        return [_task_view(task, include_history=False) for task in tasks]


def get_review(task_id: int) -> ReviewTaskView:
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        _expire_task_claim(task, _utcnow())
        _flush(session)
        return _task_view(task)


def get_review_evidence(task_id: int) -> ReviewEvidenceView:
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        if task.evidence is None:
            raise ReviewNotFoundError(f"Review task {task_id} has no persisted evidence")
        return ReviewEvidenceView(
            task_id=task.id,
            retention=task.evidence.retention,
            blocks=[OCRBlock.model_validate(block) for block in task.evidence.ocr_blocks_json],
        )


def claim_review(
    task_id: int, *, reviewer_id: str, expected_version: int, lease_seconds: int
) -> ReviewTaskView:
    now = _utcnow()
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        expired = _expire_task_claim(task, now)
        if expired:
            _flush(session)
        _assert_version(task, expected_version)
        if task.status != ReviewStatus.PENDING:
            raise ReviewConflictError(f"Review task {task.id} is not pending")
        task.status = ReviewStatus.CLAIMED
        task.claimed_by = reviewer_id
        task.claim_expires_at = now + dt.timedelta(seconds=lease_seconds)
        task.version += 1
        task.updated_at = now
        _event(task, "claimed", actor_id=reviewer_id, from_status=ReviewStatus.PENDING)
        _flush(session)
        return _task_view(task)


def release_review(
    task_id: int, *, reviewer_id: str, expected_version: int, comment: str | None = None
) -> ReviewTaskView:
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        _expire_task_claim(task, _utcnow())
        _assert_version(task, expected_version)
        _assert_claim_owner(task, reviewer_id)
        task.status = ReviewStatus.PENDING
        task.claimed_by = None
        task.claim_expires_at = None
        task.version += 1
        task.updated_at = _utcnow()
        _event(
            task,
            "released",
            actor_id=reviewer_id,
            from_status=ReviewStatus.CLAIMED,
            details={"comment": comment},
        )
        _flush(session)
        return _task_view(task)


def _set_path(payload: dict[str, Any], field_path: str, value: Any) -> None:
    parts = field_path.split(".")
    current: Any = payload
    for part in parts[:-1]:
        if isinstance(current, dict):
            if part not in current or current[part] is None:
                current[part] = {}
            elif not isinstance(current[part], (dict, list)):
                raise ReviewValidationError(f"Cannot traverse scalar in field_path={field_path!r}")
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise ReviewValidationError(f"Cannot apply correction to field_path={field_path!r}")
    leaf = parts[-1]
    if isinstance(current, dict):
        current[leaf] = value
    elif isinstance(current, list) and leaf.isdigit() and int(leaf) < len(current):
        current[int(leaf)] = value
    else:
        raise ReviewValidationError(f"Cannot apply correction to field_path={field_path!r}")


def _path_exists(payload: Any, field_path: str) -> bool:
    current = payload
    for part in field_path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return False
            current = current[part]
        elif isinstance(current, list):
            if not part.isdigit() or not 0 <= int(part) < len(current):
                return False
            current = current[int(part)]
        else:
            return False
    return True


def _validate_correction_paths(task: ReviewTask, corrections: list[FieldCorrection]) -> None:
    """A correction path is valid iff it already resolves on
    ``latest_prediction`` -- every declared schema field (dynamic or static)
    is always emitted with its full field-wrapper (evidence_ids=[],
    confidence=0.0, value=None when unseen), so any real field at any depth,
    including through list indices (e.g. line_items.0.description.value),
    always resolves. This also rejects typos/made-up paths without a separate
    schema walk.

    Replaces an earlier check that only allowed depth<=2 against a fixed leaf
    allowlist ({value, amount, currency, evidence_ids, confidence}) -- that
    couldn't express a correction into a nested object/list field at all, and
    the Studio's schema-generated field editor needs to submit exactly those
    paths for nested DynamicFieldSpec fields.
    """
    invalid = sorted(
        {
            correction.field_path
            for correction in corrections
            if not _path_exists(task.latest_prediction_json, correction.field_path)
        }
    )
    if invalid:
        raise ReviewValidationError(
            f"Correction paths do not exist in the current prediction: {invalid}"
        )


def correct_review(
    task_id: int,
    *,
    reviewer_id: str,
    expected_version: int,
    corrections: list[FieldCorrection],
    comment: str | None = None,
) -> ReviewTaskView:
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        _expire_task_claim(task, _utcnow())
        _assert_version(task, expected_version)
        _assert_claim_owner(task, reviewer_id)
        if task.kind == "agent_run":
            raise ReviewValidationError(
                "an agent-run review is approved or rejected, not corrected"
            )
        _validate_correction_paths(task, corrections)
        corrected = copy.deepcopy(task.latest_prediction_json)
        for correction in corrections:
            _set_path(corrected, correction.field_path, correction.value)
        revision = len(task.corrections) + 1
        record = ReviewCorrection(
            revision=revision,
            reviewer_id=reviewer_id,
            corrections_json=[item.model_dump(mode="json") for item in corrections],
            corrected_prediction_json=corrected,
            comment=comment,
        )
        task.corrections.append(record)
        task.latest_prediction_json = corrected
        task.version += 1
        task.updated_at = _utcnow()
        _event(
            task,
            "corrected",
            actor_id=reviewer_id,
            details={
                "revision": revision,
                "field_paths": [item.field_path for item in corrections],
            },
        )
        _flush(session)
        return _task_view(task)


def decide_review(
    task_id: int,
    *,
    reviewer_id: str,
    expected_version: int,
    decision: ReviewStatus,
    comment: str | None = None,
) -> ReviewTaskView:
    if decision not in {ReviewStatus.APPROVED, ReviewStatus.REJECTED}:
        raise ReviewValidationError("decision must be approved or rejected")
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        task = _query_task(session, task_id)
        _expire_task_claim(task, _utcnow())
        _assert_version(task, expected_version)
        _assert_claim_owner(task, reviewer_id)
        task.status = decision
        task.claimed_by = None
        task.claim_expires_at = None
        task.decided_at = _utcnow()
        task.decided_by = reviewer_id
        task.decision_comment = comment
        if task.kind == "agent_run":
            _strip_verdict_reasons(task)
        task.version += 1
        task.updated_at = task.decided_at
        _event(task, decision.value, actor_id=reviewer_id, from_status=ReviewStatus.CLAIMED)
        _flush(session)
        view = _task_view(task)
    if view.kind == "agent_run":
        # An agent run is kept only until its review is decided. The decision
        # is already committed: a failed delete must not turn it into an
        # error. The run then goes with the retention purge.
        from docie_bench.studio.agent_run_store import delete_agent_run

        try:
            delete_agent_run(view.source_request_id)
        except Exception:
            logger.warning(
                "could not delete agent run %s after its review was decided",
                view.source_request_id,
                exc_info=True,
            )
    return view


def export_annotations(
    *,
    version: str,
    split: str,
    output_root: Path,
    task_ids: list[int] | None = None,
) -> AnnotationExportView:
    if split != "train":
        raise ReviewValidationError(
            "Approved human corrections may only be exported to the train split "
            "to prevent evaluation leakage"
        )
    export_dir = output_root / version
    if export_dir.exists():
        raise ReviewConflictError(f"Annotation version {version!r} already exists")

    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        # Agent-run reviews carry no corrected fields: never training data.
        statement = select(ReviewTask).where(
            ReviewTask.status == ReviewStatus.APPROVED, ReviewTask.kind == "extraction"
        )
        if task_ids is not None:
            statement = statement.where(ReviewTask.id.in_(task_ids))
        tasks = list(session.scalars(statement.order_by(ReviewTask.id)))
        if task_ids is not None and len(tasks) != len(set(task_ids)):
            raise ReviewValidationError("All exported task_ids must exist and be approved")
        rows = [
            {
                "doc_id": task.metadata_json.get("doc_id") or task.source_request_id,
                "schema_name": task.schema_name,
                "schema_mode": "dynamic" if task.dynamic_schema_json else "static",
                "dynamic_schema": task.dynamic_schema_json,
                "ground_truth": task.latest_prediction_json,
                "metadata": {
                    **task.metadata_json,
                    "review_task_id": str(task.id),
                    "annotation_version": version,
                    "split": split,
                },
            }
            for task in tasks
        ]
        created_at = _utcnow()
        manifest = {
            "version": version,
            "split": split,
            "created_at": created_at.isoformat(),
            "task_count": len(rows),
            "source_task_ids": [task.id for task in tasks],
        }

    try:
        export_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ReviewConflictError(f"Annotation version {version!r} already exists") from exc
    annotations_path = export_dir / "annotations.jsonl"
    manifest_path = export_dir / "manifest.json"
    annotations_path.write_text(
        "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return AnnotationExportView(
        version=version,
        split=split,
        created_at=created_at,
        task_count=len(rows),
        annotations_path=str(annotations_path),
        manifest_path=str(manifest_path),
    )


def review_metrics() -> ReviewMetricsView:
    with session_scope() as maybe_session:
        session = _require_session(maybe_session)
        tasks = list(
            session.scalars(
                select(ReviewTask)
                .where(ReviewTask.kind == "extraction")
                .options(selectinload(ReviewTask.corrections), selectinload(ReviewTask.events))
            )
        )
        queue_depth = Counter(task.status for task in tasks)
        decided = [
            task for task in tasks if task.status in {ReviewStatus.APPROVED, ReviewStatus.REJECTED}
        ]
        corrected = [task for task in decided if task.corrections]
        correction_rate = len(corrected) / len(decided) if decided else None

        agreement_pairs: list[bool] = []
        for task in tasks:
            reviewer_snapshots: dict[str, dict[str, Any]] = {}
            for correction in task.corrections:
                reviewer_snapshots[correction.reviewer_id] = correction.corrected_prediction_json
            snapshots = list(reviewer_snapshots.values())
            for index, left in enumerate(snapshots):
                agreement_pairs.extend(left == right for right in snapshots[index + 1 :])
        reviewer_agreement = (
            sum(agreement_pairs) / len(agreement_pairs) if agreement_pairs else None
        )

        latencies = []
        for task in tasks:
            first_claim = next(
                (event for event in task.events if event.event_type == "claimed"),
                None,
            )
            if first_claim is not None:
                latencies.append(
                    (_as_utc(first_claim.created_at) - _as_utc(task.created_at)).total_seconds()
                )
        workload: dict[str, dict[str, int]] = defaultdict(
            lambda: {"claims": 0, "corrections": 0, "approvals": 0, "rejections": 0}
        )
        for task in tasks:
            for event in task.events:
                if event.actor_id and event.event_type in {"claimed", "approved", "rejected"}:
                    key = {
                        "claimed": "claims",
                        "approved": "approvals",
                        "rejected": "rejections",
                    }[event.event_type]
                    workload[event.actor_id][key] += 1
            for correction in task.corrections:
                workload[correction.reviewer_id]["corrections"] += 1
        return ReviewMetricsView(
            queue_depth=dict(queue_depth),
            correction_rate=correction_rate,
            reviewer_agreement=reviewer_agreement,
            average_queue_latency_seconds=sum(latencies) / len(latencies) if latencies else None,
            workload_by_reviewer=dict(workload),
        )
