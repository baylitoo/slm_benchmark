"""Firing triggers: run events, stored inputs, and the once-a-minute watcher poll.

Every trigger starts a run the same way: ``workflows/run.requested`` with a
``RunRequest`` whose ``input`` is the trigger's static input, the caller's
fields, and ``_trigger`` (who fired, when, and the files it brought, stored in
the artifact store). Watchers fire once per new object: an object is marked
seen only after its event was sent, and the event id is derived from the
object's fingerprint, so an overlapping or retried poll cannot start a second run.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import logging
import mimetypes
import re
from collections.abc import Callable
from typing import Any

import inngest

from docie_bench.inngest.client import inngest_client
from docie_bench.platform.workflows import email_watch
from docie_bench.platform.workflows import trigger_store as store
from docie_bench.platform.workflows.contracts import RUN_REQUESTED_EVENT, RunRequest
from docie_bench.platform.workflows.watchers import (
    MAX_FILE_BYTES,
    FolderWatchConfig,
    S3WatchConfig,
    WatchedObject,
    WatchError,
    list_bucket,
    list_folder,
    read_bucket_object,
    read_folder_object,
)

logger = logging.getLogger("docie_bench.workflows.triggers")

MAX_FIRES_PER_TICK = 25
# Objects that keep failing to read must not starve later arrivals, so failures
# do not count toward the fire limit; this bounds the work of one tick instead.
MAX_ATTEMPTS_PER_TICK = 100


def safe_file_name(name: str | None, fallback: str = "upload") -> str:
    leaf = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf).strip("._")
    return cleaned[:120] or fallback


def record_owner(relkey: str, tenant_id: str) -> None:
    """Let runs of ``tenant_id`` read this stored file (no-op on a base without file ACLs)."""
    try:
        from docie_bench.platform.workflows.run_store import record_file_owner
    except ImportError:
        return
    record_file_owner(relkey, tenant_id)


def store_file(
    tenant_id: str, name: str | None, content: bytes, media_type: str | None
) -> dict[str, Any]:
    """Put one input file in the artifact store, owned by ``tenant_id``; return its reference."""
    from docie_bench.studio.store import default_blob_store

    file_name = safe_file_name(name)
    kind = media_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    blob = default_blob_store().put(name=file_name, content=content, media_type=kind)
    record_owner(blob.relkey, tenant_id)
    return {
        "name": file_name,
        "relkey": blob.relkey,
        "sha256": blob.sha256,
        "size_bytes": blob.size_bytes,
        "media_type": kind,
    }


def run_event(
    trigger: dict[str, Any],
    *,
    fields: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    event_id: str = "",
    now: dt.datetime | None = None,
) -> inngest.Event:
    fired_at = (now or dt.datetime.now(dt.UTC)).isoformat()
    payload = {
        **dict(trigger.get("input") or {}),
        **(fields or {}),
        "_trigger": {
            "id": trigger["id"],
            "name": trigger["name"],
            "kind": trigger["kind"],
            "fired_at": fired_at,
            "files": [],
            **(meta or {}),
        },
    }
    request = RunRequest(workflow=trigger["workflow"], input=payload, trigger="api")
    return inngest.Event(
        name=RUN_REQUESTED_EVENT,
        data={**request.model_dump(mode="json"), "tenant_id": trigger["tenant_id"]},
        id=event_id,
    )


def object_event_id(trigger_id: str, fingerprint: str) -> str:
    return f"workflow-trigger-{trigger_id}-{fingerprint[:40]}"


# ---------------------------------------------------------------------------
# Watcher poll
# ---------------------------------------------------------------------------


def trigger_credential(trigger: dict[str, Any]) -> str | None:
    if not trigger.get("has_credential"):
        return None
    from docie_bench.studio.key_crypto import decrypt_secret

    _secret, credential = store.get_secrets(trigger["id"])
    return decrypt_secret(credential) if credential else None


def list_source(trigger: dict[str, Any]) -> tuple[list[WatchedObject], bool]:
    """Blocking: list the trigger's bucket or folder."""
    if trigger["kind"] == "s3_watch":
        config = S3WatchConfig.model_validate(trigger["config"])
        return list_bucket(config, trigger_credential(trigger))
    if trigger["kind"] == "folder_watch":
        return list_folder(FolderWatchConfig.model_validate(trigger["config"]))
    raise WatchError(f"{trigger['kind']} triggers are not polled")


def read_source(trigger: dict[str, Any], obj: WatchedObject) -> bytes:
    """Blocking: the bytes of one listed object."""
    if trigger["kind"] == "s3_watch":
        config = S3WatchConfig.model_validate(trigger["config"])
        return read_bucket_object(config, trigger_credential(trigger), obj)
    return read_folder_object(FolderWatchConfig.model_validate(trigger["config"]), obj)


def _source(trigger: dict[str, Any], obj: WatchedObject) -> dict[str, Any]:
    if trigger["kind"] == "s3_watch":
        return {"bucket": trigger["config"].get("bucket"), **obj.describe()}
    return {"folder": trigger["config"].get("path"), **obj.describe()}


async def poll_trigger(
    trigger: dict[str, Any],
    *,
    client: inngest.Inngest | None = None,
    now: dt.datetime | None = None,
) -> dict[str, int]:
    """Fire one run per new object of one watcher. Returns counts."""
    sender = client or inngest_client
    current = now or dt.datetime.now(dt.UTC)
    counts = {"fired": 0, "seen": 0, "failed": 0}
    try:
        objects, truncated = await asyncio.to_thread(list_source, trigger)
    except Exception as exc:  # noqa: BLE001 - recorded on the trigger, retried next tick
        store.record_poll(trigger["id"], at=current, error=str(exc))
        counts["failed"] += 1
        return counts

    by_fp = {obj.fingerprint: obj for obj in objects}
    if not trigger.get("baseline_at") and not trigger["config"].get("fire_existing"):
        counts["seen"] = store.mark_seen(trigger["id"], list(by_fp))
        store.record_poll(trigger["id"], at=current, error=None, baseline=True)
        return counts

    new = sorted(
        (by_fp[fp] for fp in store.unseen(trigger["id"], list(by_fp))),
        key=lambda o: o.modified,
    )
    error: str | None = None
    for obj in new[:MAX_ATTEMPTS_PER_TICK]:
        if counts["fired"] >= MAX_FIRES_PER_TICK:
            break
        if obj.size > MAX_FILE_BYTES:
            store.mark_seen(trigger["id"], [obj.fingerprint])
            error = f"Skipped {obj.key}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
            counts["failed"] += 1
            continue
        try:
            content = await asyncio.to_thread(read_source, trigger, obj)
            file_ref = await asyncio.to_thread(
                store_file, trigger["tenant_id"], obj.name, content, None
            )
        except Exception as exc:  # noqa: BLE001 - this object retries next tick
            error = str(exc)
            counts["failed"] += 1
            continue
        event = run_event(
            trigger,
            meta={"files": [file_ref], "source": _source(trigger, obj)},
            event_id=object_event_id(trigger["id"], obj.fingerprint),
            now=current,
        )
        try:
            await sender.send(event)
        except Exception as exc:  # noqa: BLE001 - queue down: stop, retry next tick
            error = f"Could not queue run: {exc}"
            counts["failed"] += 1
            break
        store.mark_seen(trigger["id"], [obj.fingerprint])
        store.record_fire(trigger["id"], at=current)
        counts["fired"] += 1

    if truncated:
        error = error or (
            f"The source lists more than {len(objects)} objects; narrow the prefix or pattern."
        )
    else:
        store.prune_seen(trigger["id"], set(by_fp))
    store.record_poll(trigger["id"], at=current, error=error, baseline=True)
    return counts


# ---------------------------------------------------------------------------
# Mailbox poll
# ---------------------------------------------------------------------------


def email_event_id(trigger_id: str, uidvalidity: int, uid: int) -> str:
    return object_event_id(trigger_id, hashlib.sha256(f"{uidvalidity}:{uid}".encode()).hexdigest())


def _poll_mailbox_blocking(
    trigger: dict[str, Any],
    send: Callable[[inngest.Event], Any],
    current: dt.datetime,
    counts: dict[str, int],
) -> str | None:
    """One pass over the mailbox; returns the error to record, if any.

    The cursor moves past a message once its run is queued (or once it is
    filtered out or too large), so each message starts at most one run; the
    event id is derived from (UIDVALIDITY, UID) to cover a crash in between.
    """
    trigger_id = trigger["id"]
    config = email_watch.ImapWatchConfig.model_validate(trigger["config"])
    cursor = store.get_cursor(trigger_id)
    error: str | None = None
    with email_watch.open_mailbox(config, trigger_credential(trigger)) as box:
        status = box.status()
        if cursor is None or cursor[0] != status.uidvalidity:
            # First poll, or the server renumbered the folder: never replay it.
            replay = cursor is None and config.fire_existing
            last_uid = 0 if replay else status.uidnext - 1
            store.set_cursor(trigger_id, status.uidvalidity, last_uid)
            if not replay:
                counts["seen"] += status.messages
                return None
        else:
            last_uid = cursor[1]
        box.select(readonly=config.post_action == "none")
        limit = config.max_size_mb * 1024 * 1024
        for uid in box.uids_after(last_uid)[:MAX_FIRES_PER_TICK]:
            try:
                size = box.size(uid)
                raw = box.fetch(uid) if size is not None and size <= limit else None
            except Exception as exc:  # noqa: BLE001 - this message retries next tick
                error = str(exc)
                counts["failed"] += 1
                break
            if size is not None and size > limit:
                error = f"Skipped message UID {uid}: larger than {config.max_size_mb} MB"
                counts["failed"] += 1
            if raw is None:
                store.set_cursor(trigger_id, status.uidvalidity, uid)
                continue
            try:
                parsed = email_watch.parse_message(raw)
                attachments = email_watch.selected_attachments(config, parsed)
            except Exception as exc:  # noqa: BLE001 - a malformed message must not wedge the folder
                error = f"Skipped message UID {uid}: could not be parsed ({exc})"
                counts["failed"] += 1
                store.set_cursor(trigger_id, status.uidvalidity, uid)
                continue
            if attachments is None:
                counts["seen"] += 1
                store.set_cursor(trigger_id, status.uidvalidity, uid)
                continue
            try:
                tenant = trigger["tenant_id"]
                files = [store_file(tenant, a.name, a.content, a.media_type) for a in attachments]
                files.append(store_file(tenant, f"message-{uid}.eml", raw, "message/rfc822"))
            except Exception as exc:  # noqa: BLE001
                error = f"Could not store message UID {uid}: {exc}"
                counts["failed"] += 1
                break
            event = run_event(
                trigger,
                meta={
                    "files": files,
                    "email": parsed.describe(),
                    "source": {
                        "host": config.host,
                        "mailbox": config.username,
                        "folder": config.folder,
                        "uidvalidity": status.uidvalidity,
                        "uid": uid,
                        "size": size,
                    },
                },
                event_id=email_event_id(trigger_id, status.uidvalidity, uid),
                now=current,
            )
            try:
                send(event)
            except Exception as exc:  # noqa: BLE001 - queue down: stop, retry next tick
                error = f"Could not queue run: {exc}"
                counts["failed"] += 1
                break
            store.set_cursor(trigger_id, status.uidvalidity, uid)
            store.record_fire(trigger_id, at=current)
            counts["fired"] += 1
            try:
                box.post_action(uid)
            except Exception as exc:  # noqa: BLE001 - the run started; never refire for this
                error = f"Run started for UID {uid}, but the post-action failed: {exc}"
    return error


async def poll_mailbox(
    trigger: dict[str, Any],
    *,
    client: inngest.Inngest | None = None,
    now: dt.datetime | None = None,
) -> dict[str, int]:
    """Fire one run per new message of one IMAP trigger. Returns counts."""
    sender = client or inngest_client
    current = now or dt.datetime.now(dt.UTC)
    counts = {"fired": 0, "seen": 0, "failed": 0}
    loop = asyncio.get_running_loop()

    def send(event: inngest.Event) -> Any:
        return asyncio.run_coroutine_threadsafe(sender.send(event), loop).result(timeout=60)

    try:
        error = await asyncio.to_thread(_poll_mailbox_blocking, trigger, send, current, counts)
    except Exception as exc:  # noqa: BLE001 - recorded on the trigger, retried next tick
        error = str(exc)
        counts["failed"] += 1
    store.record_poll(trigger["id"], at=current, error=error, baseline=True)
    return counts


async def poll_all(
    client: inngest.Inngest | None = None, now: dt.datetime | None = None
) -> dict[str, int]:
    totals = {"triggers": 0, "fired": 0, "seen": 0, "failed": 0}
    for trigger in store.enabled_watchers():
        totals["triggers"] += 1
        try:
            poll = poll_mailbox if trigger["kind"] == "email_imap" else poll_trigger
            counts = await poll(trigger, client=client, now=now)
        except Exception:  # noqa: BLE001 - one broken trigger never blocks the rest
            logger.exception("trigger %s: poll failed", trigger.get("id"))
            totals["failed"] += 1
            continue
        for key, value in counts.items():
            totals[key] += value
    return totals


@inngest_client.create_function(
    fn_id="workflow-triggers-poll",
    trigger=inngest.TriggerCron(cron="* * * * *"),
    concurrency=[inngest.Concurrency(limit=1)],
)
async def workflow_triggers_poll_job(ctx: inngest.Context) -> dict[str, int]:
    """Start a run for every new object in a watched bucket or folder, or new email."""

    async def _poll() -> dict[str, int]:
        return await poll_all()

    return await ctx.step.run("poll-watchers", _poll)
