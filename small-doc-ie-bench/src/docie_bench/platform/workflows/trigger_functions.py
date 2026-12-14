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
import logging
import mimetypes
import re
from typing import Any

import inngest

from docie_bench.inngest.client import inngest_client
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


def safe_file_name(name: str | None, fallback: str = "upload") -> str:
    leaf = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf).strip("._")
    return cleaned[:120] or fallback


def store_file(name: str | None, content: bytes, media_type: str | None) -> dict[str, Any]:
    """Put one input file in the artifact store and return its reference."""
    from docie_bench.studio.store import default_blob_store

    file_name = safe_file_name(name)
    kind = media_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    blob = default_blob_store().put(name=file_name, content=content, media_type=kind)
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


def _credential(trigger: dict[str, Any]) -> str | None:
    if not trigger.get("has_credential"):
        return None
    from docie_bench.studio.key_crypto import decrypt_secret

    _secret, credential = store.get_secrets(trigger["id"])
    return decrypt_secret(credential) if credential else None


def list_source(trigger: dict[str, Any]) -> tuple[list[WatchedObject], bool]:
    """Blocking: list the trigger's bucket or folder."""
    if trigger["kind"] == "s3_watch":
        return list_bucket(S3WatchConfig.model_validate(trigger["config"]), _credential(trigger))
    if trigger["kind"] == "folder_watch":
        return list_folder(FolderWatchConfig.model_validate(trigger["config"]))
    raise WatchError(f"{trigger['kind']} triggers are not polled")


def read_source(trigger: dict[str, Any], obj: WatchedObject) -> bytes:
    """Blocking: the bytes of one listed object."""
    if trigger["kind"] == "s3_watch":
        config = S3WatchConfig.model_validate(trigger["config"])
        return read_bucket_object(config, _credential(trigger), obj)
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
    for obj in new[:MAX_FIRES_PER_TICK]:
        if obj.size > MAX_FILE_BYTES:
            store.mark_seen(trigger["id"], [obj.fingerprint])
            error = f"Skipped {obj.key}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
            counts["failed"] += 1
            continue
        try:
            content = await asyncio.to_thread(read_source, trigger, obj)
            file_ref = await asyncio.to_thread(store_file, obj.name, content, None)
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


async def poll_all(
    client: inngest.Inngest | None = None, now: dt.datetime | None = None
) -> dict[str, int]:
    totals = {"triggers": 0, "fired": 0, "seen": 0, "failed": 0}
    for trigger in store.enabled_watchers():
        totals["triggers"] += 1
        try:
            counts = await poll_trigger(trigger, client=client, now=now)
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
    """Start a run for every new object in a watched bucket or folder."""

    async def _poll() -> dict[str, int]:
        return await poll_all()

    return await ctx.step.run("poll-watchers", _poll)
