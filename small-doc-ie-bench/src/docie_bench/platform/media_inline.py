"""Fetch remote media in chat messages under the egress policy (#764).

Some model servers download an ``image_url`` / ``audio_url`` / ``video_url``
themselves, from their own network, with their own address rules. For those
runtimes the API fetches each remote URL through :mod:`platform.egress` and
forwards a ``data:`` URI instead, so the operator's egress settings apply.
"""

from __future__ import annotations

import base64
from typing import Any

from docie_bench.platform import egress

#: Runtimes whose server fetches remote media on its own. llama-server is not
#: listed: it refuses private addresses unless launched with
#: ``--media-allow-private-urls``, which this codebase never sets.
FETCHING_RUNTIMES = frozenset({"vllm"})

MEDIA_PARTS = {"image_url": "image", "audio_url": "audio", "video_url": "video"}
MAX_MEDIA_BYTES = 20 * 1024 * 1024
# Per request: fetches run one after another, each bounded by FETCH_TIMEOUT_S.
MAX_REMOTE_PARTS = 8
MAX_TOTAL_BYTES = 40 * 1024 * 1024
FETCH_TIMEOUT_S = 15.0

POLICY = egress.Policy(url_label="media URL", host_label="media host")


class MediaFetchError(ValueError):
    """A remote media URL was refused or could not be fetched."""


def needs_inlining(runtime: str | None) -> bool:
    return (runtime or "").strip().lower() in FETCHING_RUNTIMES


def _remote_url(part: Any) -> tuple[str, str] | None:
    """``(part type, url)`` for a media part that points at http(s)."""
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if not isinstance(kind, str) or kind not in MEDIA_PARTS:
        return None
    holder = part.get(kind)
    url = holder.get("url") if isinstance(holder, dict) else holder
    if isinstance(url, str) and url.strip().lower().startswith(("http://", "https://")):
        return kind, url.strip()
    return None


async def _fetch(client: Any, url: str, kind: str) -> str:
    try:
        # Checked first for a clear refusal; the client re-validates and pins.
        await egress.acheck_url(url, POLICY)
        async with client.stream("GET", url) as response:
            if response.status_code != 200:
                raise MediaFetchError(f"{kind} URL answered HTTP {response.status_code}")
            body = await egress.read_capped(response, MAX_MEDIA_BYTES)
            content_type = response.headers.get("content-type", "").split(";")[0].strip()
    except egress.EgressError as exc:
        raise MediaFetchError(str(exc)) from exc
    except egress.BodyTooLargeError as exc:
        limit_mb = MAX_MEDIA_BYTES // (1024 * 1024)
        raise MediaFetchError(f"{kind} is larger than {limit_mb} MB") from exc
    except MediaFetchError:
        raise
    except Exception as exc:  # noqa: BLE001 - network failures become a 400, not a 500
        raise MediaFetchError(f"{kind} URL could not be fetched") from exc
    expected = MEDIA_PARTS[kind]
    if not content_type.startswith(f"{expected}/"):
        raise MediaFetchError(f"{kind} URL did not return {expected} content")
    return f"data:{content_type};base64,{base64.b64encode(body).decode('ascii')}"


async def inline_remote_media(messages: list[Any], *, client: Any | None = None) -> list[Any]:
    """``messages`` with every remote media URL replaced by a data URI.

    Messages without remote media are returned as they are. Raises
    :class:`MediaFetchError` when a URL is refused by the egress policy, too
    large, or not media of the declared type.
    """
    remote = sum(
        1
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
        if _remote_url(part)
    )
    if not remote:
        return messages
    if remote > MAX_REMOTE_PARTS:
        raise MediaFetchError(f"at most {MAX_REMOTE_PARTS} remote media URLs per request")
    total = 0
    owned = client is None
    client = client or egress.async_client(FETCH_TIMEOUT_S, POLICY)
    try:
        out: list[Any] = []
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                out.append(message)
                continue
            parts: list[Any] = []
            for part in content:
                remote = _remote_url(part)
                if remote is None:
                    parts.append(part)
                    continue
                kind, url = remote
                holder = part.get(kind)
                inline = await _fetch(client, url, kind)
                total += len(inline)
                if total > MAX_TOTAL_BYTES * 4 // 3:
                    raise MediaFetchError("remote media in this request is too large in total")
                if isinstance(holder, dict):
                    parts.append({**part, kind: {**holder, "url": inline}})
                else:
                    parts.append({**part, kind: {"url": inline}})
            out.append({**message, "content": parts})
        return out
    finally:
        if owned:
            await client.aclose()
