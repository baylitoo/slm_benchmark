"""Workflow triggers (webhooks, watched buckets/folders, mailboxes) under /v1/workflows/triggers.

``router`` holds the management routes and is mounted behind ``tenant_guard``.
``hooks_router`` holds the public webhook endpoint, which authenticates each
call itself (HMAC signature or API key) and so must be mounted WITHOUT the guard.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError, model_validator
from starlette.datastructures import UploadFile

from docie_bench import authz
from docie_bench.inngest.client import inngest_client, send_or_503
from docie_bench.platform.workflows import email_watch, graph_mail
from docie_bench.platform.workflows import trigger_store as store
from docie_bench.platform.workflows.trigger_functions import (
    list_source,
    run_event,
    store_file,
    trigger_credential,
)
from docie_bench.platform.workflows.watchers import (
    FolderWatchConfig,
    S3WatchConfig,
    WatchError,
    check_bucket_endpoint,
    resolve_watch_path,
    watch_roots,
)
from docie_bench.security import TenantContext, TenantDependency, get_quota_manager

router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
hooks_router = APIRouter(prefix="/v1/workflows/hooks", tags=["Workflows"])

WORKFLOW_PATTERN = r"^[a-z][a-z0-9-]{0,62}$"
SIGNATURE_HEADER = "X-ADBI-Signature"
TIMESTAMP_HEADER = "X-ADBI-Timestamp"
SIGNATURE_TOLERANCE_SECONDS = 300
MAX_BODY_BYTES = 50 * 1024 * 1024
SAMPLE_SIZE = 20

TriggerKind = Literal["webhook", "s3_watch", "folder_watch", "email_imap", "email_graph"]
HookAuth = Literal["hmac", "api_key"]


class TriggerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    workflow: str = Field(pattern=WORKFLOW_PATTERN)
    kind: TriggerKind
    auth: HookAuth = "hmac"
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)
    input: dict[str, Any] = Field(default_factory=dict)
    secret_access_key: str | None = Field(
        default=None, description="s3_watch only; stored encrypted, never returned."
    )
    password: str | None = Field(
        default=None, description="email_imap only; stored encrypted, never returned."
    )
    client_secret: str | None = Field(
        default=None, description="email_graph only; stored encrypted, never returned."
    )

    @model_validator(mode="after")
    def _valid_config(self) -> TriggerCreate:
        self.config = validate_config(self.kind, self.config)
        if self.kind == "email_imap" and not self.password:
            raise ValueError("password is required for an email_imap trigger")
        if self.kind == "email_graph" and not self.client_secret:
            raise ValueError("client_secret is required for an email_graph trigger")
        return self


class TriggerUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    workflow: str | None = Field(default=None, pattern=WORKFLOW_PATTERN)
    auth: HookAuth | None = None
    enabled: bool | None = None
    config: dict[str, Any] | None = None
    input: dict[str, Any] | None = None
    secret_access_key: str | None = None
    password: str | None = None
    client_secret: str | None = None


class ConnectionTest(BaseModel):
    kind: Literal["email_imap", "email_graph"] = "email_imap"
    config: dict[str, Any]
    password: str = Field(default="", description="email_imap: the mailbox password.")
    client_secret: str = Field(default="", description="email_graph: the app's client secret.")

    @model_validator(mode="after")
    def _credential(self) -> ConnectionTest:
        if not (self.client_secret if self.kind == "email_graph" else self.password):
            raise ValueError("the mailbox credential is required to test the connection")
        return self


class TriggerWithSecret(BaseModel):
    trigger: dict[str, Any]
    secret: str | None = Field(default=None, description="Shown once; store it now.")


class TriggerTestResult(BaseModel):
    ok: bool
    detail: str
    event_ids: list[str] = Field(default_factory=list)
    total: int = 0
    new: int = 0
    sample: list[dict[str, Any]] = Field(default_factory=list)


class HookAccepted(BaseModel):
    trigger_id: str
    workflow: str
    event_ids: list[str]
    files: list[dict[str, Any]]


def validate_config(kind: str, config: dict[str, Any]) -> dict[str, Any]:
    try:
        if kind == "s3_watch":
            bucket = S3WatchConfig.model_validate(config)
            check_bucket_endpoint(bucket)
            return bucket.model_dump()
        if kind == "folder_watch":
            folder = FolderWatchConfig.model_validate(config)
            resolve_watch_path(folder.path)
            return folder.model_dump()
        if kind == "email_imap":
            mailbox = email_watch.ImapWatchConfig.model_validate(config)
            email_watch.check_mail_host(mailbox)
            return mailbox.model_dump()
        if kind == "email_graph":
            return graph_mail.GraphMailConfig.model_validate(config).model_dump()
    except ValidationError as exc:
        detail = exc.errors(include_url=False, include_context=False)
        raise HTTPException(status_code=422, detail=detail) from exc
    except WatchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {}


_LOCATION_KEYS = (
    "endpoint_url",
    "bucket",
    "prefix",
    "path",
    "host",
    "port",
    "username",
    "folder",
    "tenant",
    "mailbox",
)


def _location(config: dict[str, Any]) -> tuple[Any, ...]:
    """What a watcher reads from; filters and post-actions are not part of it."""
    return tuple(config.get(key) for key in _LOCATION_KEYS)


def _require_manager(tenant: TenantContext) -> None:
    legacy = tenant.operator or tenant.studio_user or not tenant.authenticated
    if not authz.decide(tenant, "workflows:write", legacy=legacy):
        raise HTTPException(
            status_code=403, detail="managing triggers needs an operator key or a Studio sign-in"
        )


def _scope(tenant: TenantContext) -> str | None:
    return None if tenant.operator or not tenant.authenticated else tenant.tenant_id


def _encrypt(value: str) -> str:
    from docie_bench.studio.key_crypto import KeyEncryptionUnavailableError, encrypt_secret

    try:
        return encrypt_secret(value)
    except KeyEncryptionUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _new_signing_secret() -> str:
    return f"whsec_{secrets.token_urlsafe(32)}"


def _get_or_404(trigger_id: str, tenant: TenantContext) -> dict[str, Any]:
    try:
        return store.get_trigger(trigger_id, _scope(tenant))
    except store.TriggerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"trigger {trigger_id!r} not found") from exc
    except store.TriggerStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/triggers")
async def list_triggers_route(tenant: TenantDependency) -> dict[str, Any]:
    from docie_bench.studio.key_crypto import encryption_configured

    return {
        "triggers": store.list_triggers(_scope(tenant)),
        "encryption_configured": encryption_configured(),
        "watch_roots": [str(root) for root in watch_roots()],
        "signature_header": SIGNATURE_HEADER,
        "timestamp_header": TIMESTAMP_HEADER,
    }


@router.post("/triggers", status_code=201, response_model=TriggerWithSecret)
async def create_trigger_route(
    payload: TriggerCreate, tenant: TenantDependency
) -> TriggerWithSecret:
    _require_manager(tenant)
    secret: str | None = None
    secret_ciphertext: str | None = None
    if payload.kind == "webhook" and payload.auth == "hmac":
        secret = _new_signing_secret()
        secret_ciphertext = _encrypt(secret)
    credential: str | None = None
    if payload.kind == "s3_watch" and payload.secret_access_key:
        credential = _encrypt(payload.secret_access_key)
    elif payload.kind == "email_imap" and payload.password:
        credential = _encrypt(payload.password)
    elif payload.kind == "email_graph" and payload.client_secret:
        credential = _encrypt(payload.client_secret)
    try:
        view = store.create_trigger(
            tenant_id=tenant.tenant_id,
            name=payload.name,
            workflow=payload.workflow,
            kind=payload.kind,
            auth=payload.auth if payload.kind == "webhook" else "none",
            enabled=payload.enabled,
            config=payload.config,
            input=payload.input,
            secret_ciphertext=secret_ciphertext,
            credential_ciphertext=credential,
        )
    except store.TriggerStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TriggerWithSecret(trigger=view, secret=secret)


@router.get("/triggers/{trigger_id}")
async def get_trigger_route(trigger_id: str, tenant: TenantDependency) -> dict[str, Any]:
    return _get_or_404(trigger_id, tenant)


@router.patch("/triggers/{trigger_id}", response_model=TriggerWithSecret)
async def update_trigger_route(
    trigger_id: str, payload: TriggerUpdate, tenant: TenantDependency
) -> TriggerWithSecret:
    _require_manager(tenant)
    current = _get_or_404(trigger_id, tenant)
    sent = payload.model_dump(
        exclude_unset=True, exclude={"secret_access_key", "password", "client_secret"}
    )
    changes = {key: value for key, value in sent.items() if value is not None}
    if "config" in changes:
        changes["config"] = validate_config(current["kind"], changes["config"])
        if current["kind"] != "webhook" and _location(current["config"]) != _location(
            changes["config"]
        ):
            # A new location starts from its own baseline, not the old one's.
            store.forget_seen(trigger_id)
            changes["baseline_at"] = None
    if payload.secret_access_key and current["kind"] == "s3_watch":
        changes["credential_ciphertext"] = _encrypt(payload.secret_access_key)
    if payload.password and current["kind"] == "email_imap":
        changes["credential_ciphertext"] = _encrypt(payload.password)
    if payload.client_secret and current["kind"] == "email_graph":
        changes["credential_ciphertext"] = _encrypt(payload.client_secret)
    secret: str | None = None
    if current["kind"] != "webhook":
        changes.pop("auth", None)
    elif changes.get("auth") == "hmac" and not current["has_secret"]:
        secret = _new_signing_secret()
        changes["secret_ciphertext"] = _encrypt(secret)
    view = store.update_trigger(trigger_id, _scope(tenant), changes)
    return TriggerWithSecret(trigger=view, secret=secret)


@router.delete("/triggers/{trigger_id}", status_code=204)
async def delete_trigger_route(trigger_id: str, tenant: TenantDependency) -> Response:
    _require_manager(tenant)
    _get_or_404(trigger_id, tenant)
    store.delete_trigger(trigger_id, _scope(tenant))
    return Response(status_code=204)


@router.post("/triggers/{trigger_id}/rotate-secret", response_model=TriggerWithSecret)
async def rotate_secret_route(trigger_id: str, tenant: TenantDependency) -> TriggerWithSecret:
    _require_manager(tenant)
    current = _get_or_404(trigger_id, tenant)
    if current["kind"] != "webhook" or current["auth"] != "hmac":
        raise HTTPException(status_code=409, detail="only signed webhooks have a signing secret")
    secret = _new_signing_secret()
    view = store.update_trigger(
        trigger_id, _scope(tenant), {"secret_ciphertext": _encrypt(secret)}
    )
    return TriggerWithSecret(trigger=view, secret=secret)


@router.post("/triggers/{trigger_id}/test", response_model=TriggerTestResult)
async def test_trigger_route(trigger_id: str, tenant: TenantDependency) -> TriggerTestResult:
    """Webhook: start one run marked ``_trigger.test``. Watcher: a dry-run
    listing from the API process (nothing is fired or marked seen)."""
    _require_manager(tenant)
    trigger = _get_or_404(trigger_id, tenant)
    if trigger["kind"] == "webhook":
        ids = await send_or_503(inngest_client, run_event(trigger, meta={"test": True}))
        return TriggerTestResult(ok=True, detail="Test run queued.", event_ids=ids)
    if trigger["kind"] == "email_imap":
        config = email_watch.ImapWatchConfig.model_validate(trigger["config"])
        cursor = store.get_cursor(trigger_id)
        return await _probe_mailbox(config, trigger_credential(trigger), cursor)
    if trigger["kind"] == "email_graph":
        graph = graph_mail.GraphMailConfig.model_validate(trigger["config"])
        started = store.get_delta(trigger_id) is not None
        return await _probe_graph(graph, trigger_credential(trigger), started)
    try:
        objects, truncated = await asyncio.to_thread(list_source, trigger)
    except WatchError as exc:
        return TriggerTestResult(ok=False, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - a dry run reports, never 500s
        return TriggerTestResult(ok=False, detail=f"Could not list the source: {exc}")
    fresh = store.unseen(trigger_id, [obj.fingerprint for obj in objects])
    baseline_pending = not trigger["baseline_at"] and not trigger["config"].get("fire_existing")
    new = 0 if baseline_pending else len(fresh)
    objects.sort(key=lambda o: o.modified, reverse=True)
    sample = [
        {**obj.describe(), "new": not baseline_pending and obj.fingerprint in fresh}
        for obj in objects[:SAMPLE_SIZE]
    ]
    more = "+" if truncated else ""
    detail = f"Listed {len(objects)}{more} objects; {new} would start a run on the next poll."
    if baseline_pending:
        detail += " The first poll records what is already there without starting runs."
    return TriggerTestResult(ok=True, detail=detail, total=len(objects), new=new, sample=sample)


async def _probe_mailbox(
    config: email_watch.ImapWatchConfig, password: str | None, cursor: tuple[int, int] | None
) -> TriggerTestResult:
    try:
        found = await asyncio.to_thread(
            email_watch.probe, config, password, cursor[1] if cursor else None
        )
    except WatchError as exc:
        return TriggerTestResult(ok=False, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - a connection test reports, never 500s
        return TriggerTestResult(ok=False, detail=f"Could not reach the mailbox: {exc}")
    detail = (
        f"Signed in as {config.username}. {config.folder} holds {found['messages']} "
        f"messages, {found['unseen']} unseen."
    )
    if cursor is None:
        detail += (
            " The first poll starts a run for each message already there."
            if config.fire_existing
            else " The first poll records what is already there without starting runs."
        )
    elif cursor[0] != found["uidvalidity"]:
        detail += " The server renumbered this folder; the next poll starts a new baseline."
    else:
        detail += f" {found['pending']} new since the last poll (before filters)."
    pending = found["pending"] if cursor and cursor[0] == found["uidvalidity"] else 0
    return TriggerTestResult(ok=True, detail=detail, total=found["messages"], new=pending)


async def _probe_graph(
    config: graph_mail.GraphMailConfig, secret: str | None, started: bool
) -> TriggerTestResult:
    try:
        found = await asyncio.to_thread(graph_mail.probe, config, secret)
    except WatchError as exc:
        return TriggerTestResult(ok=False, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - a connection test reports, never 500s
        return TriggerTestResult(ok=False, detail=f"Could not reach Microsoft Graph: {exc}")
    detail = (
        f"Signed in to {config.mailbox}. {found['folder']} holds {found['messages']} "
        f"messages, {found['unread']} unread."
    )
    if not started:
        detail += (
            " The first poll starts a run for each message already there."
            if config.fire_existing
            else " The first poll starts from now, without runs for what is already there."
        )
    return TriggerTestResult(ok=True, detail=detail, total=found["messages"])


@router.post("/triggers/test-connection", response_model=TriggerTestResult)
async def test_connection_route(
    payload: ConnectionTest, tenant: TenantDependency
) -> TriggerTestResult:
    """Sign in to a mailbox and count its messages; nothing is stored or changed."""
    _require_manager(tenant)
    checked = validate_config(payload.kind, payload.config)
    if payload.kind == "email_graph":
        graph = graph_mail.GraphMailConfig.model_validate(checked)
        return await _probe_graph(graph, payload.client_secret, False)
    config = email_watch.ImapWatchConfig.model_validate(checked)
    return await _probe_mailbox(config, payload.password, None)


# ---------------------------------------------------------------------------
# Public webhook
# ---------------------------------------------------------------------------


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """``sha256=<hex>`` of HMAC-SHA256(secret, "<timestamp>." + body)."""
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


def _signature_headers(request: Request) -> tuple[str, str]:
    """(timestamp, signature) when present and fresh, else 401. Checked before the body is read."""
    timestamp = request.headers.get(TIMESTAMP_HEADER, "").strip()
    signature = request.headers.get(SIGNATURE_HEADER, "").strip()
    if not (timestamp.isascii() and timestamp.isdigit()) or not (signature and signature.isascii()):
        raise HTTPException(
            status_code=401, detail=f"{SIGNATURE_HEADER} and {TIMESTAMP_HEADER} are required"
        )
    if abs(time.time() - int(timestamp)) > SIGNATURE_TOLERANCE_SECONDS:
        raise HTTPException(status_code=401, detail="timestamp outside the 5-minute window")
    return timestamp, signature


def _check_signature(trigger_id: str, timestamp: str, signature: str, body: bytes) -> None:
    from docie_bench.studio.key_crypto import KeyEncryptionUnavailableError, decrypt_secret

    ciphertext, _credential = store.get_secrets(trigger_id)
    if not ciphertext:
        raise HTTPException(status_code=401, detail="this trigger has no signing secret")
    try:
        secret = decrypt_secret(ciphertext)
    except KeyEncryptionUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    expected = sign(secret, timestamp, body).encode()
    if not hmac.compare_digest(expected, signature.encode()):
        raise HTTPException(status_code=401, detail="signature mismatch")


def _verify_api_key(request: Request, trigger: dict[str, Any]) -> None:
    key = request.headers.get("x-api-key")
    authorization = request.headers.get("authorization", "")
    if not key and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key:
        raise HTTPException(status_code=401, detail="an API key is required")
    host = request.client.host if request.client else None
    context = get_quota_manager().authenticate(key, host)
    if not context.authenticated:
        raise HTTPException(status_code=401, detail="a valid API key is required")
    if not context.operator and context.tenant_id != trigger["tenant_id"]:
        raise HTTPException(status_code=403, detail="this key cannot fire this trigger")


async def _read_capped(request: Request) -> bytes:
    """The raw body, refusing more than ``MAX_BODY_BYTES`` even without a Content-Length."""
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="body exceeds 50 MB")
        chunks.append(chunk)
    body = b"".join(chunks)
    # Starlette's form parser re-reads a cached body; the stream is now spent.
    request._body = body
    return body


async def _read_input(
    request: Request, body: bytes, tenant_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if not body:
        return {}, []
    if content_type == "application/json" or content_type.endswith("+json"):
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="body is not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=422, detail="a JSON body must be an object")
        return parsed, []
    if content_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
        fields: dict[str, Any] = {}
        files: list[dict[str, Any]] = []
        form = await request.form()
        for name, value in form.multi_items():
            if isinstance(value, UploadFile):
                content = await value.read()
                files.append(
                    await asyncio.to_thread(
                        store_file, tenant_id, value.filename, content, value.content_type
                    )
                )
            else:
                fields[name] = value
        return fields, files
    name = request.headers.get("x-adbi-filename") or "payload"
    file_ref = await asyncio.to_thread(store_file, tenant_id, name, body, content_type or None)
    return {}, [file_ref]


@hooks_router.post("/{trigger_id}", status_code=202, response_model=HookAccepted)
async def webhook_route(trigger_id: str, request: Request) -> HookAccepted:
    """Start a run of the trigger's workflow.

    Signed webhooks send ``X-ADBI-Timestamp`` (unix seconds) and
    ``X-ADBI-Signature: sha256=<hex HMAC-SHA256(secret, "<timestamp>." + body)>``.
    API-key webhooks send ``X-API-Key`` and may send ``Idempotency-Key``.
    A JSON object body becomes run input;
    multipart files and any other body are stored and passed as ``_trigger.files``.
    """
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="body exceeds 50 MB")
    try:
        trigger = store.get_trigger(trigger_id)
    except store.TriggerNotFoundError as exc:
        raise HTTPException(status_code=404, detail="trigger not found") from exc
    except store.TriggerStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if trigger["kind"] != "webhook":
        raise HTTPException(status_code=404, detail="trigger not found")

    if trigger["auth"] == "hmac":
        timestamp, signature = _signature_headers(request)
        body = await _read_capped(request)
        _check_signature(trigger_id, timestamp, signature, body)
        # The signature covers timestamp + body, so a replay maps to the same event id.
        dedupe = signature
    else:
        _verify_api_key(request, trigger)
        body = await _read_capped(request)
        dedupe = request.headers.get("idempotency-key", "")
    if not trigger["enabled"]:
        raise HTTPException(status_code=409, detail="trigger is disabled")

    fields, files = await _read_input(request, body, trigger["tenant_id"])
    event_id = (
        f"workflow-hook-{trigger_id}-{hashlib.sha256(dedupe.encode()).hexdigest()[:40]}"
        if dedupe
        else ""
    )
    event = run_event(trigger, fields=fields, meta={"files": files}, event_id=event_id)
    ids = await send_or_503(inngest_client, event)
    store.record_fire(trigger_id, at=dt.datetime.now(dt.UTC))
    return HookAccepted(
        trigger_id=trigger_id, workflow=trigger["workflow"], event_ids=ids, files=files
    )
