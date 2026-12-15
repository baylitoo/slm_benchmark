"""Delivery of a workflow payload to an output connector (webhook, S3, email).

``deliver`` never raises: every failure becomes a ``DeliveryResult`` with
``status="failed"``, so the caller can log it and decide. Network clients are
injected through ``Transports`` so tests never touch a socket or sleep.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import datetime as dt
import hashlib
import hmac
import io
import json
import smtplib
import ssl
import string
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, Field, field_validator

from docie_bench.platform import egress

ConnectorKind = Literal["webhook", "s3", "email"]
KINDS: tuple[str, ...] = ("webhook", "s3", "email")
DeliveryStatus = Literal["succeeded", "failed"]

# Write-only fields per kind: encrypted at rest, never returned by the API.
SECRET_FIELDS: dict[str, tuple[str, ...]] = {
    "webhook": ("signing_secret", "authorization"),
    "s3": ("secret_access_key",),
    "email": ("password",),
}

# Variables a prefix/subject template may use.
TEMPLATE_VARS = frozenset(
    {"workflow", "run_id", "step_id", "connector", "date", "time", "timestamp"}
)

SIGNATURE_HEADER = "X-ADBI-Signature"
TIMESTAMP_HEADER = "X-ADBI-Timestamp"
DELIVERY_HEADER = "X-ADBI-Delivery"
_RESERVED_HEADERS = {
    h.lower() for h in (SIGNATURE_HEADER, TIMESTAMP_HEADER, DELIVERY_HEADER, "content-type")
}
# Credential-bearing headers must go through the encrypted ``authorization`` secret.
_CREDENTIAL_HEADERS = {"authorization", "proxy-authorization", "cookie", "x-api-key"}
_MAX_BACKOFF_SECONDS = 30.0
_MAX_ERROR_CHARS = 500


def _template_fields(template: str) -> set[str]:
    try:
        return {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    except ValueError as exc:
        raise ValueError(f"invalid template {template!r}: {exc}") from exc


def _check_template(template: str) -> str:
    unknown = _template_fields(template) - TEMPLATE_VARS
    if unknown:
        allowed = ", ".join(sorted(TEMPLATE_VARS))
        raise ValueError(
            f"unknown template variable(s) {sorted(unknown)}; use any of: {allowed}"
        )
    return template


class WebhookConfig(BaseModel):
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=10.0, gt=0, le=30)
    max_attempts: int = Field(default=3, ge=1, le=5)

    @field_validator("url")
    @classmethod
    def _absolute(cls, value: str) -> str:
        parts = urlsplit(value.strip())
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("url must be an absolute http:// or https:// URL")
        return value.strip()

    @field_validator("headers")
    @classmethod
    def _no_reserved(cls, value: dict[str, str]) -> dict[str, str]:
        clash = sorted(k for k in value if k.lower() in _RESERVED_HEADERS)
        if clash:
            raise ValueError(f"headers {clash} are set by the connector")
        credentials = sorted(k for k in value if k.lower() in _CREDENTIAL_HEADERS)
        if credentials:
            raise ValueError(
                f"headers {credentials} carry credentials; set the 'authorization' secret instead"
            )
        return value


class S3Config(BaseModel):
    bucket: str = Field(min_length=3, max_length=63)
    endpoint_url: str | None = None
    region: str | None = Field(default=None, pattern=r"^[a-z0-9-]{0,32}$")
    # Required: without explicit keys boto3 would fall back to the server's own
    # credentials (the model store's), letting a connector write anywhere they can.
    access_key_id: str = Field(min_length=1)
    prefix: str = "{workflow}/{date}/{run_id}/"
    format: Literal["json", "jsonl", "csv"] = "json"

    @field_validator("endpoint_url")
    @classmethod
    def _endpoint(cls, value: str | None) -> str | None:
        if not value or not value.strip():
            return None
        parts = urlsplit(value.strip())
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("endpoint_url must be an absolute http:// or https:// URL")
        return value.strip().rstrip("/")

    @field_validator("prefix")
    @classmethod
    def _safe_prefix(cls, value: str) -> str:
        if ".." in value.split("/") or value.startswith("/"):
            raise ValueError("prefix must be relative and must not contain '..'")
        return _check_template(value)


class EmailConfig(BaseModel):
    host: str = Field(min_length=1)
    port: int = Field(default=587, ge=1, le=65535)
    security: Literal["starttls", "ssl", "none"] = "starttls"
    username: str | None = None
    from_address: str = Field(min_length=3)
    to: list[str] = Field(min_length=1, max_length=50)
    subject: str = "Workflow {workflow} results"
    format: Literal["csv", "json"] = "csv"

    @field_validator("to")
    @classmethod
    def _addresses(cls, value: list[str]) -> list[str]:
        cleaned = [v.strip() for v in value if v.strip()]
        bad = [v for v in cleaned if "@" not in v]
        if bad or not cleaned:
            raise ValueError(f"invalid recipient(s): {bad or value}")
        return cleaned

    @field_validator("subject")
    @classmethod
    def _subject(cls, value: str) -> str:
        return _check_template(value)


CONFIG_MODELS: dict[str, type[BaseModel]] = {
    "webhook": WebhookConfig,
    "s3": S3Config,
    "email": EmailConfig,
}


def validate_config(kind: str, config: dict[str, Any]) -> dict[str, Any]:
    """Normalized config for ``kind``; raises ``ValueError`` on bad input."""
    model = CONFIG_MODELS.get(kind)
    if model is None:
        raise ValueError(f"unknown connector kind {kind!r}")
    return model.model_validate(config).model_dump(mode="json")


def check_destination(kind: str, config: dict[str, Any]) -> None:
    """Refuse a connector target the egress policy does not allow (``EgressError``).
    Run when a connector is saved and again before every delivery."""
    if kind == "webhook":
        egress.check_url(str(config.get("url") or ""))
    elif kind == "s3" and config.get("endpoint_url"):
        egress.check_url(str(config["endpoint_url"]))
    elif kind == "email":
        egress.check_host(str(config.get("host") or ""))


@dataclass
class Connector:
    name: str
    kind: str
    config: dict[str, Any]
    secrets: dict[str, str] = field(default_factory=dict)


class DeliveryContext(BaseModel):
    workflow: str = "manual"
    run_id: str | None = None
    step_id: str | None = None
    filename: str | None = None
    test: bool = False


class DeliveryResult(BaseModel):
    status: DeliveryStatus
    attempts: int = 0
    target: str = ""
    response_status: int | None = None
    bytes: int = 0
    sha256: str | None = None
    duration_ms: int = 0
    error: str | None = None


class DeliveryError(RuntimeError):
    def __init__(self, message: str, *, response_status: int | None = None) -> None:
        super().__init__(message)
        self.response_status = response_status


@dataclass
class Transports:
    http_client: Callable[[float], httpx.AsyncClient] = field(
        default=lambda timeout: egress.async_client(timeout)
    )
    s3_client: Callable[[S3Config, dict[str, str]], Any] = field(
        default=lambda config, secrets: _boto3_client(config, secrets)
    )
    smtp: Callable[[EmailConfig], smtplib.SMTP] = field(
        default=lambda config: _smtp_connection(config)
    )
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    now: Callable[[], dt.datetime] = field(default=lambda: dt.datetime.now(dt.UTC))


# --- payload shaping -------------------------------------------------------


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def to_csv(payload: Any) -> str:
    """List of objects -> rows; one object -> one row; scalars -> a ``value`` column.
    Nested values are JSON-encoded in their cell."""
    if isinstance(payload, dict):
        rows: list[dict[str, Any]] = [payload]
    elif isinstance(payload, list):
        rows = [r if isinstance(r, dict) else {"value": r} for r in payload]
    else:
        rows = [{"value": payload}]
    columns: list[str] = []
    for row in rows:
        for key in row:
            if str(key) not in columns:
                columns.append(str(key))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(row.get(col)) for col in columns])
    return buffer.getvalue()


def serialize(payload: Any, fmt: str) -> tuple[bytes, str, str]:
    """``(body, content_type, extension)`` for ``fmt`` (json, jsonl, csv)."""
    if fmt == "csv":
        return to_csv(payload).encode("utf-8"), "text/csv", "csv"
    if fmt == "jsonl":
        items = payload if isinstance(payload, list) else [payload]
        text = "".join(json.dumps(i, ensure_ascii=False, default=str) + "\n" for i in items)
        return text.encode("utf-8"), "application/x-ndjson", "jsonl"
    body = json.dumps(payload, ensure_ascii=False, default=str, indent=2)
    return body.encode("utf-8"), "application/json", "json"


def template_values(connector: Connector, ctx: DeliveryContext, now: dt.datetime) -> dict[str, str]:
    return {
        "workflow": ctx.workflow,
        "run_id": ctx.run_id or "manual",
        "step_id": ctx.step_id or "output",
        "connector": connector.name,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H%M%S"),
        "timestamp": str(int(now.timestamp())),
    }


def render(template: str, values: dict[str, str]) -> str:
    return template.format_map(values)


def _safe_filename(name: str) -> str:
    cleaned = name.replace("\\", "/").split("/")[-1].strip()
    return "" if cleaned in {"", ".", ".."} else cleaned


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """``sha256=<hex>`` of HMAC-SHA256 over ``"<timestamp>." + body``."""
    mac = hmac.new(secret.encode("utf-8"), timestamp.encode("ascii") + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def _redact_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


# --- kinds -----------------------------------------------------------------


def _retry_delay(attempt: int, response: httpx.Response | None) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return min(float(retry_after), _MAX_BACKOFF_SECONDS)
    return min(2.0 ** (attempt - 1), _MAX_BACKOFF_SECONDS)


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


async def _send_webhook(
    connector: Connector,
    payload: Any,
    ctx: DeliveryContext,
    transports: Transports,
    result: DeliveryResult,
) -> None:
    config = WebhookConfig.model_validate(connector.config)
    result.target = _redact_url(config.url)
    envelope = {
        "event": "workflow.test" if ctx.test else "workflow.delivery",
        "connector": connector.name,
        "workflow": ctx.workflow,
        "run_id": ctx.run_id,
        "step_id": ctx.step_id,
        "sent_at": transports.now().isoformat(),
        "data": payload,
    }
    body = json.dumps(envelope, ensure_ascii=False, default=str).encode("utf-8")
    result.bytes = len(body)
    result.sha256 = hashlib.sha256(body).hexdigest()
    delivery_id = f"dlv_{uuid.uuid4().hex}"
    secret = connector.secrets.get("signing_secret")
    authorization = connector.secrets.get("authorization")

    async with transports.http_client(config.timeout_seconds) as client:
        for attempt in range(1, config.max_attempts + 1):
            result.attempts = attempt
            timestamp = str(int(transports.now().timestamp()))
            headers = {
                **config.headers,
                "Content-Type": "application/json",
                DELIVERY_HEADER: delivery_id,
                TIMESTAMP_HEADER: timestamp,
            }
            if secret:
                headers[SIGNATURE_HEADER] = sign(secret, timestamp, body)
            if authorization:
                headers["Authorization"] = authorization
            response: httpx.Response | None = None
            try:
                response = await client.post(config.url, content=body, headers=headers)
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
                status: int | None = None
            else:
                status = response.status_code
                result.response_status = status
                if 200 <= status < 300:
                    return
                # No excerpt of the response body: it can echo the payload, and
                # this error is persisted in the delivery log.
                error = f"HTTP {status} {response.reason_phrase}".strip()
                if not _retryable(status):
                    raise DeliveryError(error, response_status=status)
            if attempt == config.max_attempts:
                raise DeliveryError(error, response_status=status)
            await transports.sleep(_retry_delay(attempt, response))


def _boto3_client(config: S3Config, secrets: dict[str, str]) -> Any:
    try:
        import boto3  # noqa: PLC0415 - optional dependency, imported on use
        from botocore.config import Config  # noqa: PLC0415
    except ImportError as exc:
        raise DeliveryError(
            "S3 connectors need boto3; install the 's3' extra "
            "(pip install 'small-doc-ie-bench[s3]')"
        ) from exc
    return boto3.client(
        "s3",
        endpoint_url=config.endpoint_url or None,
        region_name=config.region or "us-east-1",
        aws_access_key_id=config.access_key_id,
        aws_secret_access_key=secrets["secret_access_key"],
        # Path-style addressing: RustFS and other self-hosted stores do not
        # serve virtual-host buckets.
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3}),
    )


async def _send_s3(
    connector: Connector,
    payload: Any,
    ctx: DeliveryContext,
    transports: Transports,
    result: DeliveryResult,
) -> None:
    config = S3Config.model_validate(connector.config)
    if not connector.secrets.get("secret_access_key"):
        raise DeliveryError("S3 connector has no secret access key")
    body, content_type, ext = serialize(payload, config.format)
    values = template_values(connector, ctx, transports.now())
    prefix = render(config.prefix, values)
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    unique = uuid.uuid4().hex[:8]
    default_name = f"{values['step_id']}-{values['time']}-{unique}.{ext}"
    filename = _safe_filename(ctx.filename or "") or default_name
    key = prefix + filename
    result.target = f"s3://{config.bucket}/{key}"
    result.bytes = len(body)
    result.sha256 = hashlib.sha256(body).hexdigest()
    result.attempts = 1
    client = transports.s3_client(config, connector.secrets)
    try:
        await asyncio.to_thread(
            client.put_object, Bucket=config.bucket, Key=key, Body=body, ContentType=content_type
        )
    except DeliveryError:
        raise
    except Exception as exc:  # noqa: BLE001 - botocore raises many types
        raise DeliveryError(f"{type(exc).__name__}: {exc}") from exc


def _smtp_connection(config: EmailConfig) -> smtplib.SMTP:
    return egress.smtp_connection(
        config.host, config.port, implicit_tls=config.security == "ssl", timeout=30
    )


def build_email(
    connector: Connector, payload: Any, ctx: DeliveryContext, now: dt.datetime
) -> tuple[EmailMessage, bytes]:
    config = EmailConfig.model_validate(connector.config)
    body, content_type, ext = serialize(payload, config.format)
    values = template_values(connector, ctx, now)
    message = EmailMessage()
    message["From"] = config.from_address
    message["To"] = ", ".join(config.to)
    message["Subject"] = render(config.subject, values)
    rows = len(payload) if isinstance(payload, list) else 1
    message.set_content(
        f"Workflow: {values['workflow']}\nRun: {values['run_id']}\nStep: {values['step_id']}\n"
        f"Records: {rows}\n\nThe results are attached ({ext.upper()})."
    )
    maintype, subtype = content_type.split("/", 1)
    default_name = f"{values['workflow']}-{values['run_id']}.{ext}"
    filename = _safe_filename(ctx.filename or "") or default_name
    message.add_attachment(body, maintype=maintype, subtype=subtype, filename=filename)
    return message, body


def _smtp_send(
    config: EmailConfig, password: str | None, message: EmailMessage, transports: Transports
) -> None:
    smtp = transports.smtp(config)
    try:
        if config.security == "starttls":
            smtp.starttls(context=ssl.create_default_context())
        if config.username:
            smtp.login(config.username, password or "")
        refused = smtp.send_message(message)
        if refused:
            raise DeliveryError("recipients refused: " + ", ".join(sorted(refused)))
    finally:
        with contextlib.suppress(smtplib.SMTPException):
            smtp.quit()


async def _send_email(
    connector: Connector,
    payload: Any,
    ctx: DeliveryContext,
    transports: Transports,
    result: DeliveryResult,
) -> None:
    config = EmailConfig.model_validate(connector.config)
    message, body = build_email(connector, payload, ctx, transports.now())
    result.target = "email:" + ",".join(config.to)
    result.bytes = len(body)
    result.sha256 = hashlib.sha256(body).hexdigest()
    result.attempts = 1
    try:
        await asyncio.to_thread(
            _smtp_send, config, connector.secrets.get("password"), message, transports
        )
    except (smtplib.SMTPException, OSError) as exc:
        raise DeliveryError(f"{type(exc).__name__}: {exc}") from exc


_SENDERS = {"webhook": _send_webhook, "s3": _send_s3, "email": _send_email}


async def deliver(
    connector: Connector,
    payload: Any,
    ctx: DeliveryContext | None = None,
    *,
    transports: Transports | None = None,
) -> DeliveryResult:
    """Send ``payload`` through ``connector``; never raises."""
    ctx = ctx or DeliveryContext()
    transports = transports or Transports()
    result = DeliveryResult(status="failed")
    started = time.perf_counter()
    sender = _SENDERS.get(connector.kind)
    try:
        if sender is None:
            raise DeliveryError(f"unknown connector kind {connector.kind!r}")
        try:
            await asyncio.to_thread(check_destination, connector.kind, connector.config)
        except egress.EgressError as exc:
            raise DeliveryError(f"destination refused: {exc}") from exc
        await sender(connector, payload, ctx, transports, result)
        result.status = "succeeded"
    except DeliveryError as exc:
        result.error = str(exc)[:_MAX_ERROR_CHARS]
        if exc.response_status is not None:
            result.response_status = exc.response_status
    except Exception as exc:  # noqa: BLE001 - a delivery failure is data, not a crash
        result.error = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
    result.duration_ms = int((time.perf_counter() - started) * 1000)
    return result


SAMPLE_PAYLOAD: list[dict[str, Any]] = [
    {"document": "invoice-0001.pdf", "supplier": "Acme SARL", "total": 1250.0, "currency": "EUR"},
    {"document": "invoice-0002.pdf", "supplier": "Globex SAS", "total": 89.9, "currency": "EUR"},
]

