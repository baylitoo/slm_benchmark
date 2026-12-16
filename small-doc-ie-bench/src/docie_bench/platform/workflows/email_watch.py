"""IMAP mailbox watching: sign in, read messages by UID, parse them.

A message is addressed by (UIDVALIDITY, UID). The poll keeps the last UID it
handled per trigger; a changed UIDVALIDITY means the server renumbered the
folder, so the poll starts a new baseline instead of replaying the folder.
Messages are fetched with ``BODY.PEEK[]`` so reading never marks them seen;
only the configured post-action changes the mailbox.
"""

from __future__ import annotations

import base64
import contextlib
import email
import email.policy
import imaplib
import re
import ssl
from collections.abc import Iterator
from dataclasses import dataclass, field
from email.message import EmailMessage
from html.parser import HTMLParser
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from docie_bench.platform import egress
from docie_bench.platform.workflows.watchers import WatchError

IMAP_TIMEOUT_SECONDS = 30.0
# The full message travels as an .eml file; the event carries a bounded preview.
MAX_BODY_CHARS = 32_000
MAX_HEADER_CHARS = 2_000

ImapSecurity = Literal["tls", "starttls"]
PostAction = Literal["none", "mark_seen", "move"]


class ImapWatchConfig(BaseModel):
    host: str = Field(min_length=1, max_length=255)
    port: int = Field(default=993, ge=1, le=65535)
    security: ImapSecurity = "tls"
    username: str = Field(min_length=1, max_length=320)
    folder: str = Field(default="INBOX", min_length=1, max_length=255)
    from_pattern: str = Field(default="", description="Regex searched in the From header.")
    subject_pattern: str = Field(default="", description="Regex searched in the Subject.")
    extensions: list[str] = Field(
        default_factory=list,
        description="e.g. ['.pdf']; when set, only messages with such an attachment start a run.",
    )
    max_size_mb: int = Field(default=25, ge=1, le=50)
    post_action: PostAction = "none"
    move_to: str = ""
    fire_existing: bool = False

    @field_validator("host")
    @classmethod
    def _host(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", value):
            raise ValueError("host must be a hostname or IP address, without a scheme")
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
    def _move_target(self) -> ImapWatchConfig:
        self.move_to = self.move_to.strip()
        if self.post_action == "move":
            if not self.move_to:
                raise ValueError("move_to is required when post_action is 'move'")
            if self.move_to == self.folder:
                raise ValueError("move_to must differ from the watched folder")
        return self


@dataclass(frozen=True)
class FolderStatus:
    uidvalidity: int
    uidnext: int
    messages: int
    unseen: int


@dataclass
class Attachment:
    name: str
    content: bytes
    media_type: str


@dataclass
class ParsedEmail:
    headers: dict[str, str]
    text: str
    truncated: bool
    attachments: list[Attachment] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {**self.headers, "text": self.text, "text_truncated": self.truncated}


def encode_mailbox_name(name: str) -> str:
    """A folder name in IMAP modified UTF-7 (RFC 3501 section 5.1.3).

    Printable ASCII stays as is, ``&`` becomes ``&-``, and each run of other
    characters becomes ``&`` + base64 of its UTF-16BE form (``,`` for ``/``,
    no padding) + ``-``. So "Factures reçues" is sent as "Factures re&AOc-ues".
    """
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            encoded = base64.b64encode("".join(run).encode("utf-16-be")).decode("ascii")
            out.append("&" + encoded.rstrip("=").replace("/", ",") + "-")
            run.clear()

    for char in name:
        if 0x20 <= ord(char) <= 0x7E:
            flush()
            out.append("&-" if char == "&" else char)
        else:
            run.append(char)
    flush()
    return "".join(out)


def quote_mailbox(name: str) -> str:
    escaped = encode_mailbox_name(name).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, BaseException) and value.args:
        return _text(value.args[0])
    return str(value)


def connect(config: ImapWatchConfig) -> imaplib.IMAP4:
    """Open a TLS connection (implicit TLS or STARTTLS) to the address the
    egress policy validated. Tests replace this."""
    conn = egress.imap_connection(
        config.host,
        config.port,
        implicit_tls=config.security == "tls",
        timeout=IMAP_TIMEOUT_SECONDS,
    )
    if config.security != "tls":
        conn.starttls(ssl_context=ssl.create_default_context())
    return conn


def check_mail_host(config: ImapWatchConfig) -> None:
    """Refuse a mail server the egress policy does not allow (``WatchError``)."""
    try:
        egress.check_host(config.host)
    except egress.EgressError as exc:
        raise WatchError(f"host is not an allowed destination: {exc}") from exc


class Mailbox:
    """A signed-in IMAP session on one folder."""

    def __init__(self, conn: Any, config: ImapWatchConfig) -> None:
        self.conn = conn
        self.config = config
        self._capabilities: set[str] | None = None

    def status(self) -> FolderStatus:
        typ, data = self.conn.status(
            quote_mailbox(self.config.folder), "(MESSAGES UIDNEXT UIDVALIDITY UNSEEN)"
        )
        line = _text(data[0]) if data and data[0] is not None else ""
        if typ != "OK":
            raise WatchError(f"Folder {self.config.folder!r} is not readable: {line}".strip())
        values = {k.upper(): int(v) for k, v in re.findall(r"([A-Za-z]+) (\d+)", line)}
        if "UIDVALIDITY" not in values or "UIDNEXT" not in values:
            raise WatchError(
                f"The server returned no UIDVALIDITY/UIDNEXT for {self.config.folder!r}"
            )
        return FolderStatus(
            uidvalidity=values["UIDVALIDITY"],
            uidnext=values["UIDNEXT"],
            messages=values.get("MESSAGES", 0),
            unseen=values.get("UNSEEN", 0),
        )

    def select(self, *, readonly: bool) -> None:
        typ, data = self.conn.select(quote_mailbox(self.config.folder), readonly=readonly)
        if typ != "OK":
            raise WatchError(f"Could not open folder {self.config.folder!r}: {_text(data[0])}")

    def uids_after(self, last_uid: int) -> list[int]:
        # "n:*" always includes the highest UID even when it is below n.
        typ, data = self.conn.uid("SEARCH", None, f"UID {last_uid + 1}:*")
        if typ != "OK":
            raise WatchError(f"UID SEARCH failed: {_text(data[0]) if data else ''}")
        found = {int(x) for x in b" ".join(d for d in data if d).split()} if data else set()
        return sorted(uid for uid in found if uid > last_uid)

    def size(self, uid: int) -> int | None:
        """RFC822.SIZE, or None when the message is gone."""
        typ, data = self.conn.uid("FETCH", str(uid), "(RFC822.SIZE)")
        if typ != "OK":
            raise WatchError(f"FETCH size of UID {uid} failed")
        for item in data or []:
            line = _text(item[0] if isinstance(item, tuple) else item)
            match = re.search(r"RFC822\.SIZE (\d+)", line)
            if match:
                return int(match.group(1))
        return None

    def fetch(self, uid: int) -> bytes | None:
        typ, data = self.conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
        if typ != "OK":
            raise WatchError(f"FETCH of UID {uid} failed")
        for item in data or []:
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                return item[1]
        return None

    def capabilities(self) -> set[str]:
        if self._capabilities is None:
            typ, data = self.conn.capability()
            words = _text(data[0]).upper().split() if typ == "OK" and data else []
            self._capabilities = set(words)
        return self._capabilities

    def post_action(self, uid: int) -> None:
        action = self.config.post_action
        if action == "mark_seen":
            self._ok(self.conn.uid("STORE", str(uid), "+FLAGS", "(\\Seen)"), "mark seen")
        elif action == "move":
            target = quote_mailbox(self.config.move_to)
            if "MOVE" in self.capabilities():
                self._ok(self.conn.uid("MOVE", str(uid), target), "move")
                return
            self._ok(self.conn.uid("COPY", str(uid), target), "copy")
            self._ok(self.conn.uid("STORE", str(uid), "+FLAGS", "(\\Deleted)"), "flag deleted")
            if "UIDPLUS" in self.capabilities():
                # Expunges only this UID; without UIDPLUS it stays flagged \Deleted.
                self._ok(self.conn.xatom("UID", "EXPUNGE", str(uid)), "expunge")

    @staticmethod
    def _ok(result: tuple[str, Any], what: str) -> None:
        typ, data = result
        if typ != "OK":
            detail = _text(data[0]) if data else ""
            raise WatchError(f"Could not {what}: {detail}".strip())


@contextlib.contextmanager
def open_mailbox(config: ImapWatchConfig, password: str | None) -> Iterator[Mailbox]:
    check_mail_host(config)
    try:
        conn = connect(config)
    except (OSError, imaplib.IMAP4.error, ssl.SSLError, egress.EgressError) as exc:
        raise WatchError(f"Could not connect to {config.host}:{config.port}: {_text(exc)}") from exc
    try:
        try:
            conn.login(config.username, password or "")
        except imaplib.IMAP4.error as exc:
            raise WatchError(f"Sign-in refused for {config.username}: {_text(exc)}") from exc
        yield Mailbox(conn, config)
    finally:
        with contextlib.suppress(Exception):
            conn.logout()


def probe(
    config: ImapWatchConfig, password: str | None, last_uid: int | None = None
) -> dict[str, Any]:
    """Sign in and describe the folder without changing it."""
    with open_mailbox(config, password) as box:
        status = box.status()
        pending = 0
        if last_uid is not None:
            box.select(readonly=True)
            pending = len(box.uids_after(last_uid))
    return {
        "uidvalidity": status.uidvalidity,
        "messages": status.messages,
        "unseen": status.unseen,
        "pending": pending,
    }


# ---------------------------------------------------------------------------
# Parsing and filters
# ---------------------------------------------------------------------------


class _HTMLText(HTMLParser):
    _SKIP = {"script", "style", "head", "title"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skipping = max(0, self._skipping - 1)
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _part_text(part: EmailMessage) -> str:
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError):
        payload = part.get_payload(decode=True)
        content = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else ""
    return content if isinstance(content, str) else ""


def parse_message(raw: bytes) -> ParsedEmail:
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    headers = {
        "from": str(msg.get("From", "")),
        "to": str(msg.get("To", "")),
        "cc": str(msg.get("Cc", "")),
        "subject": str(msg.get("Subject", "")),
        "date": str(msg.get("Date", "")),
        "message_id": str(msg.get("Message-ID", "")).strip(),
    }
    headers = {k: v[:MAX_HEADER_CHARS] for k, v in headers.items()}
    text = ""
    body = msg.get_body(preferencelist=("plain", "html"))
    if isinstance(body, EmailMessage):
        content = _part_text(body)
        text = html_to_text(content) if body.get_content_subtype() == "html" else content.strip()
    attachments: list[Attachment] = []
    for part in msg.iter_attachments():
        if not isinstance(part, EmailMessage):
            continue
        name = part.get_filename()
        payload = part.get_payload(decode=True)
        if not name or not isinstance(payload, bytes):
            continue
        attachments.append(
            Attachment(name=name, content=payload, media_type=part.get_content_type())
        )
    return ParsedEmail(
        headers=headers,
        text=text[:MAX_BODY_CHARS],
        truncated=len(text) > MAX_BODY_CHARS,
        attachments=attachments,
    )


def selected_attachments(config: ImapWatchConfig, parsed: ParsedEmail) -> list[Attachment] | None:
    """Attachments to store, or None when the message does not pass the filters."""
    if config.from_pattern and not re.search(config.from_pattern, parsed.headers["from"], re.I):
        return None
    if config.subject_pattern and not re.search(
        config.subject_pattern, parsed.headers["subject"], re.I
    ):
        return None
    if not config.extensions:
        return parsed.attachments
    kept = [a for a in parsed.attachments if a.name.lower().endswith(tuple(config.extensions))]
    return kept or None
