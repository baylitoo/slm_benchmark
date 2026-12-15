"""Right-to-erasure (GDPR art. 17) requests across every data class.

A request is searched once (findings = row references + matched field
paths, per class), reviewed by an operator, then executed: rows are deleted,
or redacted in place where deleting them would break a parent record. The
subject identifiers are only ever held in memory; storage and logs see
keyed digests.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from docie_bench.platform.security import retention as engine
from docie_bench.platform.security import retention_store as store
from docie_bench.settings import get_settings
from docie_bench.storage.db import isoformat, session_scope

logger = logging.getLogger("docie_bench.platform.security.erasure")

IdentifierKind = Literal["email", "phone", "name", "customer_id"]

_EMAIL = re.compile(r"[^\s@<>()\[\],;:\"']+@[^\s@<>()\[\],;:\"']+\.[^\s@<>()\[\],;:\"']+")
_PHONE = re.compile(r"\+?\d[\d\s().\-/]{4,}\d")
_PHONE_TAIL = 9
_MIN_PHONE_DIGITS = 6


class ErasureError(RuntimeError):
    pass


class ErasureNotFoundError(ErasureError):
    pass


class ErasureConflictError(ErasureError):
    pass


class InvalidIdentifierError(ErasureError):
    pass


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", stripped).split())


def _digits(text: str) -> str:
    digits = re.sub(r"\D", "", text)
    return digits[2:] if digits.startswith("00") else digits


def normalize(kind: IdentifierKind, value: str) -> str:
    raw = value.strip()
    if kind == "email":
        normalized = raw.casefold()
        if not _EMAIL.fullmatch(normalized):
            raise InvalidIdentifierError("not a valid email address")
    elif kind == "phone":
        normalized = _digits(raw)
        if len(normalized) < _MIN_PHONE_DIGITS:
            raise InvalidIdentifierError(
                f"a phone number needs at least {_MIN_PHONE_DIGITS} digits"
            )
    elif kind == "name":
        normalized = _fold(raw)
        if len(normalized) < 3:
            raise InvalidIdentifierError("a name needs at least 3 characters")
    else:
        normalized = raw.casefold()
        if len(normalized) < 3:
            raise InvalidIdentifierError("a customer id needs at least 3 characters")
    return normalized


def _phone_tail(digits: str) -> str:
    return digits[-_PHONE_TAIL:]


@dataclass(frozen=True)
class SubjectMatcher:
    """Normalized matching: emails case-insensitively, phones on their
    last nine digits (so ``06 12...`` matches ``+33 6 12...``), names
    accent- and case-insensitively in either token order, ids as tokens."""

    identifiers: tuple[tuple[IdentifierKind, str], ...]

    def matches(self, text: str) -> bool:
        lowered = text.casefold()
        folded: str | None = None
        for kind, value in self.identifiers:
            if kind == "email":
                if value in lowered and re.search(
                    rf"(?<![\w.%+-]){re.escape(value)}(?![\w%+-]|\.\w)", lowered
                ):
                    return True
            elif kind == "phone":
                # Containment, not equality: a run of digits can swallow a
                # neighbour (a postcode); over-matching is reviewed, a miss is not.
                tail = _phone_tail(value)
                if any(tail in _digits(c) for c in _PHONE.findall(text)):
                    return True
            elif kind == "name":
                folded = folded if folded is not None else f" {_fold(text)} "
                tokens = value.split()
                if f" {value} " in folded or (
                    len(tokens) > 1 and f" {' '.join(reversed(tokens))} " in folded
                ):
                    return True
            elif re.search(
                rf"(?<![0-9a-z]){re.escape(value)}(?![0-9a-z])", lowered
            ):
                return True
        return False

    def match_paths(self, value: Any, path: str) -> list[str]:
        return [p for p, text in engine.walk_scalars(value, path) if self.matches(text)]


def _hmac_key(salt: str) -> bytes:
    settings = get_settings()
    secret = (
        settings.api_key_encryption_key.get_secret_value()
        or settings.studio_session_secret.get_secret_value()
    )
    return (secret + ":" + salt).encode()


def digest(kind: str, normalized: str, salt: str) -> str:
    return hmac.new(_hmac_key(salt), f"{kind}:{normalized}".encode(), hashlib.sha256).hexdigest()


def _matcher(identifiers: Sequence[tuple[IdentifierKind, str]]) -> SubjectMatcher:
    if not identifiers:
        raise InvalidIdentifierError("at least one identifier is required")
    normalized: list[tuple[IdentifierKind, str]] = []
    for index, (kind, value) in enumerate(identifiers):
        try:
            normalized.append((kind, normalize(kind, value)))
        except InvalidIdentifierError as exc:
            # Position, never the value.
            raise InvalidIdentifierError(f"identifier {index + 1} ({kind}): {exc}") from None
    return SubjectMatcher(tuple(dict.fromkeys(normalized)))


def create_request(
    *,
    tenant: str,
    identifiers: Sequence[tuple[IdentifierKind, str]],
    actor: str | None,
) -> dict[str, Any]:
    """Search every data class for the subject and store the review list."""
    matcher = _matcher(identifiers)
    salt = secrets.token_hex(16)
    with session_scope() as maybe:
        session = store.ready(maybe)
        rules = store.rules_for(session, tenant)
        findings: dict[str, Any] = {}
        for data_class in engine.registry():
            if not engine.searchable(data_class) or not data_class.available(session):
                continue
            found = data_class.find_subject(session, tenant, matcher)
            rule = rules.get(data_class.name)
            findings[data_class.name] = {
                "action": data_class.erase_action,
                "count": len(found),
                "truncated": len(found) >= engine.MAX_REFS_PER_CLASS,
                "legal_hold": bool(rule.legal_hold) if rule else False,
                "fields": sorted({p for f in found for p in f.fields})[:50],
                "refs": [{"ref": f.ref, "fields": f.fields} for f in found],
            }
        row = store.ErasureRequest(
            id=store.new_erasure_id(),
            tenant_id=tenant,
            status="review",
            created_by=actor,
            identifiers_json=[
                {"kind": kind, "digest": digest(kind, value, salt)}
                for kind, value in matcher.identifiers
            ],
            salt=salt,
            findings_json=findings,
            created_at=store.utcnow(),
        )
        session.add(row)
        session.flush()
        logger.info(
            "erasure request %s searched tenant=%s found=%d",
            row.id,
            tenant,
            sum(f["count"] for f in findings.values()),
        )
        return store.erasure_view(row)


def _get(session: Session, request_id: str, tenant: str) -> store.ErasureRequest:
    row = session.get(store.ErasureRequest, request_id)
    if row is None or row.tenant_id != tenant:
        raise ErasureNotFoundError("erasure request not found")
    return row


def get_request(request_id: str, *, tenant: str) -> dict[str, Any]:
    with session_scope() as maybe:
        return store.erasure_view(_get(store.ready(maybe), request_id, tenant))


def list_requests(*, tenant: str, limit: int = 100) -> list[dict[str, Any]]:
    with session_scope() as maybe:
        session = store.ready(maybe)
        rows = session.scalars(
            select(store.ErasureRequest)
            .where(store.ErasureRequest.tenant_id == tenant)
            .order_by(store.ErasureRequest.created_at.desc())
            .limit(limit)
        )
        return [store.erasure_view(row) for row in rows]


def _seal(certificate: dict[str, Any]) -> dict[str, Any]:
    canonical = json.dumps(certificate, sort_keys=True, separators=(",", ":"))
    return {**certificate, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def _erase_all(
    tenant: str, findings: dict[str, Any], holds: set[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Erase class by class, one transaction each; blobs go after commit."""
    classes = engine.by_name()
    lines: list[dict[str, Any]] = []
    retained: list[str] = []
    for name, finding in findings.items():
        found = int(finding.get("count", 0))
        data_class = classes.get(name)
        erased = 0
        if found and name in holds:
            retained.append(name)
        elif found and data_class is not None:
            refs = [
                engine.Finding(ref=str(r["ref"]), fields=list(r.get("fields", [])))
                for r in finding.get("refs", [])
            ]
            with session_scope() as maybe:
                session = store.ready(maybe)
                session.info["retention_holds"] = holds
                if data_class.available(session):
                    erased = data_class.erase_subject(session, tenant, refs)
                if session.info.pop("retention_held_rows", 0):
                    retained.append(name)
                blobs = set(engine.pending_blobs(session))
            engine.reap_blobs(blobs)
        lines.append(
            {"name": name, "action": finding.get("action"), "found": found, "erased": erased}
        )
    return lines, retained


def execute_request(request_id: str, *, tenant: str, actor: str | None) -> dict[str, Any]:
    """Erase every reviewed finding and issue the certificate.

    Classes under a legal hold at execution time are retained and listed on
    the certificate as such. A class whose search hit the reference cap was
    only partly erased: the request ends ``incomplete`` and a new search
    finds the rest.
    """
    now = store.utcnow()
    with session_scope() as maybe:
        session = store.ready(maybe)
        row = _get(session, request_id, tenant)
        # Claimed with a conditional update so two concurrent executions
        # never both run: only one moves the row out of "review".
        model = store.ErasureRequest
        claim = session.execute(
            update(model)
            .where(model.id == request_id, model.tenant_id == tenant, model.status == "review")
            .values(status="executing")
            .execution_options(synchronize_session=False)
        )
        if getattr(claim, "rowcount", 0) != 1:
            raise ErasureConflictError("erasure request was already executed")
        findings = dict(row.findings_json or {})
        holds = {name for name, rule in store.rules_for(session, tenant).items() if rule.legal_hold}
    try:
        lines, retained = _erase_all(tenant, findings, holds)
    except Exception:
        with session_scope() as maybe:
            _get(store.ready(maybe), request_id, tenant).status = "review"
        raise
    not_searchable = [c.name for c in engine.registry() if not engine.searchable(c)]
    incomplete = sorted(name for name, f in findings.items() if f.get("truncated"))
    with session_scope() as maybe:
        session = store.ready(maybe)
        row = _get(session, request_id, tenant)
        certificate = _seal(
            {
                "certificate_id": f"cert_{row.id.removeprefix('er_')}",
                "request_id": row.id,
                "tenant_id": tenant,
                "requested_at": isoformat(store.aware(row.created_at)),
                "issued_at": isoformat(now),
                "operator": actor,
                "identifiers": row.identifiers_json,
                "classes": lines,
                "retained_under_legal_hold": retained,
                "not_searchable": not_searchable,
                "incomplete_search": incomplete,
                "total_erased": sum(line["erased"] for line in lines),
            }
        )
        row.status = "incomplete" if incomplete else "completed"
        row.executed_at = now
        row.executed_by = actor
        row.certificate_json = certificate
        # The references pointed at erased rows; keep only the counts.
        row.findings_json = {
            name: {k: v for k, v in f.items() if k != "refs"} for name, f in findings.items()
        }
        session.flush()
        view = store.erasure_view(row)
    logger.info(
        "erasure request %s executed tenant=%s erased=%d",
        request_id,
        tenant,
        certificate["total_erased"],
    )
    engine.record_audit(
        action="retention.erasure",
        verdict="allowed",
        tenant_id=tenant,
        counts={line["name"]: line["erased"] for line in lines if line["erased"]},
        request_id=request_id,
    )
    return view


def certificate(request_id: str, *, tenant: str) -> dict[str, Any]:
    with session_scope() as maybe:
        row = _get(store.ready(maybe), request_id, tenant)
        if row.certificate_json is None:
            raise ErasureConflictError("erasure request has not been executed yet")
        return dict(row.certificate_json)


__all__ = [
    "ErasureConflictError",
    "ErasureError",
    "ErasureNotFoundError",
    "IdentifierKind",
    "InvalidIdentifierError",
    "SubjectMatcher",
    "certificate",
    "create_request",
    "digest",
    "execute_request",
    "get_request",
    "list_requests",
    "normalize",
]
