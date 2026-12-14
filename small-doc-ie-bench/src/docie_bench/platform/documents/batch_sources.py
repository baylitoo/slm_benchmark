"""S3-compatible bucket prefixes (RustFS in the fleet, AWS, R2...) as batch input.

Only buckets listed in ``DOCIE_BATCH_S3_BUCKETS`` can be read, with the
server's own credentials (the standard AWS env/config chain). The endpoint is
``DOCIE_BATCH_S3_ENDPOINT_URL``, else the model store's. ``boto3`` is optional
and imported on use.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath
from typing import Any


class SourceError(Exception):
    """The source cannot be used; ``status`` is the HTTP code to answer with."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def allowed_buckets() -> set[str]:
    raw = os.getenv("DOCIE_BATCH_S3_BUCKETS", "")
    return {b.strip() for b in raw.split(",") if b.strip()}


def parse_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise SourceError(422, "source_uri must look like s3://bucket/prefix/")
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    if not bucket:
        raise SourceError(422, "source_uri has no bucket")
    buckets = allowed_buckets()
    if not buckets:
        raise SourceError(
            400, "bucket import is not configured on this platform (DOCIE_BATCH_S3_BUCKETS)"
        )
    if bucket not in buckets:
        raise SourceError(403, f"bucket {bucket!r} is not enabled for batch import")
    return bucket, prefix


def _client() -> Any:
    try:
        import boto3  # noqa: PLC0415 - optional dependency
    except ImportError as exc:
        raise SourceError(
            501, "bucket import needs boto3 (install the 's3' extra on the API and workers)"
        ) from exc
    endpoint = os.getenv("DOCIE_BATCH_S3_ENDPOINT_URL", "").strip() or None
    region = os.getenv("DOCIE_BATCH_S3_REGION", "").strip() or None
    if endpoint is None:
        from docie_bench.settings import get_settings

        settings = get_settings()
        endpoint = getattr(settings, "model_store_s3_endpoint_url", None)
        region = region or getattr(settings, "model_store_s3_region", None)
    return boto3.client("s3", endpoint_url=endpoint, region_name=region)


def _max_bytes() -> int:
    from docie_bench.settings import get_settings

    return int(get_settings().max_upload_bytes)


def _too_large(key: str, limit: int) -> SourceError:
    return SourceError(413, f"{key} exceeds the {limit // (1024 * 1024)} MB upload limit")


def list_objects(
    uri: str, *, suffixes: set[str], limit: int, client: Any | None = None
) -> list[dict[str, Any]]:
    """``{filename, source_key, size_bytes}`` for every document under the prefix."""
    bucket, prefix = parse_uri(uri)
    s3 = client or _client()
    max_bytes = _max_bytes()
    out: list[dict[str, Any]] = []
    try:
        pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for page in pages:
            for obj in page.get("Contents") or []:
                key = str(obj["Key"])
                path = PurePosixPath(key)
                if key.endswith("/") or path.suffix.lower() not in suffixes:
                    continue
                if int(obj.get("Size") or 0) > max_bytes:
                    raise _too_large(key, max_bytes)
                out.append(
                    {"filename": path.name, "source_key": key, "size_bytes": obj.get("Size")}
                )
                if len(out) > limit:
                    raise SourceError(413, f"a batch is capped at {limit} files")
    except SourceError:
        raise
    except Exception as exc:  # noqa: BLE001 - any client error is one clean 502
        raise SourceError(502, f"could not list {uri}: {exc}") from exc
    if not out:
        raise SourceError(422, f"no supported documents under {uri}")
    return out


def fetch_object(uri: str, key: str, client: Any | None = None) -> bytes:
    bucket, _ = parse_uri(uri)
    s3 = client or _client()
    max_bytes = _max_bytes()
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    # Bounded read: the object may have grown since it was listed.
    data = bytes(body.read(max_bytes + 1))
    if len(data) > max_bytes:
        raise _too_large(key, max_bytes)
    return data
