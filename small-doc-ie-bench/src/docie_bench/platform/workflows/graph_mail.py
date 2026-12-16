"""Microsoft 365 mailboxes through Microsoft Graph (#757).

Exchange Online refuses password IMAP, so an M365 mailbox is read with an
Entra app registration (client credentials, application permission
``Mail.Read``, or ``Mail.ReadWrite`` for a post-action). New messages come from
a delta query on the folder; the ``@odata.nextLink`` / ``@odata.deltaLink`` to
resume from is the trigger's cursor. Every request goes to
``login.microsoftonline.com`` or ``graph.microsoft.com`` only, and a stored
link is checked against that before the bearer token is sent with it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, Field, field_validator, model_validator

from docie_bench.platform import egress
from docie_bench.platform.workflows.watchers import WatchError

LOGIN_HOST = "login.microsoftonline.com"
GRAPH_HOST = "graph.microsoft.com"
GRAPH_ROOT = f"https://{GRAPH_HOST}/v1.0"
POLICY = egress.Policy(
    builtin_hosts=frozenset({LOGIN_HOST, GRAPH_HOST}),
    require_listed=True,
    url_label="Microsoft Graph URL",
    host_label="Microsoft Graph",
)
TIMEOUT_SECONDS = 20.0
# Messages handled per poll: one delta page.
PAGE_SIZE = 25
_SELECT = "id,receivedDateTime,subject,from,hasAttachments,internetMessageId"

GraphPostAction = Literal["none", "mark_read", "move"]

_GUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_DOMAIN = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9-]{1,63})+"
_MAILBOX = r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@" + _DOMAIN
# A well-known folder name (inbox, archive, ...) or a Graph folder id.
_FOLDER = r"[A-Za-z0-9_=+\-]{1,200}"


class GraphMailConfig(BaseModel):
    tenant: str = Field(description="Directory (tenant) id, or its primary domain.")
    client_id: str = Field(description="Application (client) id of the app registration.")
    mailbox: str = Field(description="The mailbox address (user principal name).")
    folder: str = Field(
        default="inbox", description="A well-known folder name (inbox, archive) or a folder id."
    )
    from_pattern: str = Field(default="", description="Regex searched in the From address.")
    subject_pattern: str = Field(default="", description="Regex searched in the Subject.")
    extensions: list[str] = Field(default_factory=list)
    max_size_mb: int = Field(default=25, ge=1, le=50)
    post_action: GraphPostAction = "none"
    move_to: str = ""
    fire_existing: bool = False

    @field_validator("tenant")
    @classmethod
    def _tenant(cls, value: str) -> str:
        value = value.strip()
        if not (re.fullmatch(_GUID, value) or re.fullmatch(_DOMAIN, value)):
            raise ValueError("tenant must be a directory id (GUID) or a domain")
        return value

    @field_validator("client_id")
    @classmethod
    def _client_id(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(_GUID, value):
            raise ValueError("client_id must be the application (client) id, a GUID")
        return value

    @field_validator("mailbox")
    @classmethod
    def _mailbox(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(_MAILBOX, value):
            raise ValueError("mailbox must be an email address")
        return value

    @field_validator("folder", "move_to")
    @classmethod
    def _folder(cls, value: str) -> str:
        value = value.strip()
        if value and not re.fullmatch(_FOLDER, value):
            raise ValueError("use a well-known folder name (inbox, archive) or a folder id")
        return value

    @field_validator("from_pattern", "subject_pattern")
    @classmethod
    def _regex(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regular expression: {exc}") from exc
        return value

    @field_validator("extensions")
    @classmethod
    def _extensions(cls, value: list[str]) -> list[str]:
        cleaned = [e.strip().lower() for e in value if e.strip()]
        return [e if e.startswith(".") else f".{e}" for e in cleaned]

    @model_validator(mode="after")
    def _move_target(self) -> GraphMailConfig:
        if self.post_action == "move":
            if not self.move_to:
                raise ValueError("move_to is required when post_action is 'move'")
            if self.move_to.lower() == self.folder.lower():
                raise ValueError("move_to must differ from the watched folder")
        return self


class DeltaExpiredError(WatchError):
    """Graph no longer knows the stored delta token; start a new round."""


@dataclass
class DeltaPage:
    messages: list[dict[str, Any]]
    next_link: str | None
    delta_link: str | None


_tokens: dict[str, tuple[str, float]] = {}
_tokens_lock = threading.Lock()


def _check_link(url: str) -> str:
    """A stored or returned link, only if it points at Graph over https."""
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() != GRAPH_HOST:
        raise WatchError("Refused a delta link that does not point at Microsoft Graph")
    return url


def _client() -> httpx.Client:
    return egress.sync_client(TIMEOUT_SECONDS, POLICY)


def _error(response: httpx.Response, what: str) -> WatchError:
    code = ""
    try:
        body = response.json()
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            code = str(error.get("code") or "")
        elif isinstance(error, str):
            code = error
    except ValueError:
        pass
    if response.status_code == 429:
        return WatchError(f"{what}: Microsoft Graph is throttling this app; retrying next poll")
    detail = f" ({code})" if code else ""
    return WatchError(f"{what}: HTTP {response.status_code}{detail}")


def access_token(config: GraphMailConfig, secret: str | None) -> str:
    """An app-only token for Graph, cached in memory until a minute before expiry."""
    if not secret:
        raise WatchError("No client secret is stored for this trigger")
    key = hashlib.sha256(f"{config.tenant}\0{config.client_id}\0{secret}".encode()).hexdigest()
    with _tokens_lock:
        cached = _tokens.get(key)
        if cached and cached[1] > time.monotonic():
            return cached[0]
    url = f"https://{LOGIN_HOST}/{quote(config.tenant, safe='')}/oauth2/v2.0/token"
    with _client() as client:
        response = client.post(
            url,
            data={
                "grant_type": "client_credentials",
                "client_id": config.client_id,
                "client_secret": secret,
                "scope": f"https://{GRAPH_HOST}/.default",
            },
        )
    if response.status_code != 200:
        raise _error(response, "Sign-in to Microsoft Entra refused")
    body = response.json()
    token = str(body.get("access_token") or "")
    if not token:
        raise WatchError("Microsoft Entra returned no access token")
    lifetime = float(body.get("expires_in") or 3600)
    with _tokens_lock:
        _tokens[key] = (token, time.monotonic() + max(60.0, lifetime - 60.0))
    return token


def _headers(token: str, **extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", 'Prefer': 'IdType="ImmutableId"', **extra}


def _mailbox_path(config: GraphMailConfig) -> str:
    return f"{GRAPH_ROOT}/users/{quote(config.mailbox, safe='@')}"


def first_delta_link(config: GraphMailConfig, since: dt.datetime | None) -> str:
    """The URL that starts a delta round, from ``since`` (or the whole folder)."""
    url = (
        f"{_mailbox_path(config)}/mailFolders/{quote(config.folder, safe='')}"
        f"/messages/delta?$select={_SELECT}"
    )
    if since is not None:
        # A stored watermark may come back without its zone (SQLite); it is UTC.
        aware = since if since.tzinfo else since.replace(tzinfo=dt.UTC)
        stamp = aware.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        url += f"&$filter=receivedDateTime+ge+{stamp}"
    return url


def delta_page(config: GraphMailConfig, token: str, link: str) -> DeltaPage:
    with _client() as client:
        response = client.get(
            _check_link(link),
            headers=_headers(token, Prefer=f'odata.maxpagesize={PAGE_SIZE}, IdType="ImmutableId"'),
        )
    if response.status_code == 410 or (
        400 <= response.status_code < 500 and "syncStateNotFound" in response.text
    ):
        raise DeltaExpiredError("The folder's change token expired; a new round starts")
    if response.status_code != 200:
        raise _error(response, f"Reading {config.folder} of {config.mailbox} failed")
    body = response.json()
    messages = [
        m for m in body.get("value") or [] if isinstance(m, dict) and "@removed" not in m
    ]
    next_link = body.get("@odata.nextLink")
    delta_link = body.get("@odata.deltaLink")
    return DeltaPage(
        messages=messages,
        next_link=_check_link(next_link) if next_link else None,
        delta_link=_check_link(delta_link) if delta_link else None,
    )


def fetch_mime(config: GraphMailConfig, token: str, message_id: str, limit: int) -> bytes:
    """The raw message (RFC 822), at most ``limit`` bytes."""
    url = f"{_mailbox_path(config)}/messages/{quote(message_id, safe='')}/$value"
    with _client() as client, client.stream("GET", url, headers=_headers(token)) as response:
        if response.status_code != 200:
            raise _error(response, "Downloading the message failed")
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise egress.BodyTooLargeError
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > limit:
                raise egress.BodyTooLargeError
            chunks.append(chunk)
    return b"".join(chunks)


def post_action(config: GraphMailConfig, token: str, message_id: str) -> None:
    if config.post_action == "none":
        return
    url = f"{_mailbox_path(config)}/messages/{quote(message_id, safe='')}"
    with _client() as client:
        if config.post_action == "mark_read":
            response = client.patch(url, headers=_headers(token), json={"isRead": True})
            what = "Marking the message read"
        else:
            response = client.post(
                f"{url}/move", headers=_headers(token), json={"destinationId": config.move_to}
            )
            what = f"Moving the message to {config.move_to}"
    if response.status_code not in (200, 201):
        raise _error(response, what)


def probe(config: GraphMailConfig, secret: str | None) -> dict[str, Any]:
    """Sign in and describe the folder without changing it."""
    token = access_token(config, secret)
    url = f"{_mailbox_path(config)}/mailFolders/{quote(config.folder, safe='')}"
    with _client() as client:
        select = "displayName,totalItemCount,unreadItemCount"
        response = client.get(url, headers=_headers(token), params={"$select": select})
    if response.status_code != 200:
        raise _error(response, f"Opening {config.folder} of {config.mailbox} failed")
    body = response.json()
    return {
        "folder": str(body.get("displayName") or config.folder),
        "messages": int(body.get("totalItemCount") or 0),
        "unread": int(body.get("unreadItemCount") or 0),
    }


def sender_of(message: dict[str, Any]) -> str:
    address = (message.get("from") or {}).get("emailAddress") or {}
    name = str(address.get("name") or "")
    mail = str(address.get("address") or "")
    return f"{name} <{mail}>" if name and mail else mail or name


def passes_header_filters(config: GraphMailConfig, message: dict[str, Any]) -> bool:
    """The From/Subject/attachment filters that need no download."""
    if config.from_pattern and not re.search(config.from_pattern, sender_of(message), re.I):
        return False
    if config.subject_pattern and not re.search(
        config.subject_pattern, str(message.get("subject") or ""), re.I
    ):
        return False
    return not (config.extensions and message.get("hasAttachments") is False)


def message_fingerprint(message_id: str) -> str:
    return hashlib.sha256(message_id.encode()).hexdigest()
