"""Listing and fetching for watched sources: S3-compatible buckets and server
folders.

Buckets are read with boto3 when it is installed, otherwise with plain
ListObjectsV2/GetObject requests signed with AWS Signature V4, so any
S3-compatible server (RustFS, Garage, SeaweedFS, AWS S3) works without the
optional dependency. Folders are only readable under the roots listed in
``DOCIE_WORKFLOW_WATCH_ROOTS``; with the variable unset, folder watching is off.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fnmatch
import hashlib
import hmac
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, Field, field_validator

from docie_bench.platform import egress

WATCH_ROOTS_ENV = "DOCIE_WORKFLOW_WATCH_ROOTS"
MAX_LISTED = 10_000
MAX_FILE_BYTES = 50 * 1024 * 1024
# A folder file younger than this may still be being written.
SETTLE_SECONDS = 10.0
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


class WatchError(RuntimeError):
    """The source could not be listed or read; the message is user-facing."""


class S3WatchConfig(BaseModel):
    endpoint_url: str | None = Field(
        default=None,
        description="S3-compatible endpoint, e.g. http://rustfs:9000. Empty for AWS S3.",
    )
    bucket: str = Field(min_length=3, max_length=63, pattern=r"^[a-z0-9][a-z0-9.\-]+$")
    prefix: str = ""
    region: str = Field(default="us-east-1", pattern=r"^[a-z0-9-]{0,32}$")
    access_key_id: str = ""
    suffixes: list[str] = Field(default_factory=list, description="e.g. ['.pdf', '.png']")
    path_style: bool = True
    fire_existing: bool = False

    @field_validator("endpoint_url")
    @classmethod
    def _endpoint(cls, value: str | None) -> str | None:
        if not value:
            return None
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("endpoint_url must be an http(s) URL")
        return value.rstrip("/")


class FolderWatchConfig(BaseModel):
    path: str = Field(min_length=1)
    pattern: str = "*"
    recursive: bool = False
    fire_existing: bool = False


@dataclass(frozen=True)
class WatchedObject:
    key: str
    version: str
    size: int
    modified: dt.datetime

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(f"{self.key}\0{self.version}".encode()).hexdigest()

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "size": self.size,
            "modified": self.modified.isoformat(),
            "version": self.version,
        }


def _matches(name: str, suffixes: list[str]) -> bool:
    if not suffixes:
        return True
    lowered = name.lower()
    return any(lowered.endswith(s.lower()) for s in suffixes)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def watch_roots() -> list[Path]:
    raw = os.environ.get(WATCH_ROOTS_ENV, "")
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def resolve_watch_path(path: str) -> Path:
    """The resolved folder, or ``WatchError`` when it is outside every allowed root."""
    roots = watch_roots()
    if not roots:
        raise WatchError(
            f"Folder watching is off: set {WATCH_ROOTS_ENV} to the folders the server may read."
        )
    candidate = Path(path).expanduser().resolve()
    for root in roots:
        if candidate == root or root in candidate.parents:
            return candidate
    allowed = ", ".join(str(r) for r in roots)
    raise WatchError(f"{path} is outside the allowed watch roots ({allowed}).")


def list_folder(
    config: FolderWatchConfig, *, now: float | None = None
) -> tuple[list[WatchedObject], bool]:
    root = resolve_watch_path(config.path)
    if not root.is_dir():
        raise WatchError(f"{root} is not a readable folder on this server.")
    cutoff = (now if now is not None else time.time()) - SETTLE_SECONDS
    candidates = root.rglob("*") if config.recursive else root.iterdir()
    found: list[WatchedObject] = []
    truncated = False
    for path in candidates:
        if path.name.startswith(".") or not path.is_file():
            continue
        # A link out of the watched folder is not part of it.
        if root not in path.resolve().parents:
            continue
        if not fnmatch.fnmatch(path.name, config.pattern or "*"):
            continue
        stat = path.stat()
        if stat.st_mtime > cutoff:
            continue
        if len(found) >= MAX_LISTED:
            truncated = True
            break
        found.append(
            WatchedObject(
                key=path.relative_to(root).as_posix(),
                version=f"{stat.st_mtime_ns}:{stat.st_size}",
                size=stat.st_size,
                modified=dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.UTC),
            )
        )
    return found, truncated


def read_folder_object(config: FolderWatchConfig, obj: WatchedObject) -> bytes:
    root = resolve_watch_path(config.path)
    target = (root / obj.key).resolve()
    if root not in target.parents:
        raise WatchError(f"{obj.key} escapes the watched folder.")
    return target.read_bytes()


# ---------------------------------------------------------------------------
# Buckets
# ---------------------------------------------------------------------------


def check_bucket_endpoint(config: S3WatchConfig) -> None:
    """Refuse a custom endpoint the egress policy does not allow (``WatchError``).
    Without one the host is AWS's own, built from the validated bucket and region."""
    if not config.endpoint_url:
        return
    try:
        egress.check_url(_bucket_base(config)[0])
    except egress.EgressError as exc:
        raise WatchError(f"endpoint_url is not an allowed destination: {exc}") from exc


def _boto3_available() -> bool:
    try:
        import boto3  # noqa: F401, PLC0415 - optional dependency
    except ImportError:
        return False
    return True


def list_bucket(
    config: S3WatchConfig,
    secret_access_key: str | None,
    *,
    transport: httpx.BaseTransport | None = None,
    use_boto3: bool | None = None,
) -> tuple[list[WatchedObject], bool]:
    boto = _boto3_available() if use_boto3 is None else use_boto3
    check_bucket_endpoint(config)
    try:
        if boto and transport is None:
            return _list_boto3(config, secret_access_key)
        return _list_sigv4(config, secret_access_key, transport)
    except WatchError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any client/transport failure as one message
        raise WatchError(f"Could not list s3://{config.bucket}/{config.prefix}: {exc}") from exc


def read_bucket_object(
    config: S3WatchConfig,
    secret_access_key: str | None,
    obj: WatchedObject,
    *,
    transport: httpx.BaseTransport | None = None,
    use_boto3: bool | None = None,
) -> bytes:
    """The listed revision only: an object overwritten since the listing fails
    with HTTP 412 and is read again, as its new revision, on the next poll."""
    boto = _boto3_available() if use_boto3 is None else use_boto3
    match = {"IfMatch": f'"{obj.version}"'} if obj.version else {}
    check_bucket_endpoint(config)
    try:
        if boto and transport is None:
            client = _boto3_client(config, secret_access_key)
            body = client.get_object(Bucket=config.bucket, Key=obj.key, **match)["Body"]
            return bytes(body.read())
        url, host, path = _object_url(config, obj.key)
        extra = {"If-Match": match["IfMatch"]} if match else {}
        response = _signed_get(
            config, secret_access_key, url, host, path, {}, transport, extra_headers=extra
        )
        return response.content
    except WatchError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise WatchError(f"Could not read s3://{config.bucket}/{obj.key}: {exc}") from exc


def _boto3_client(config: S3WatchConfig, secret_access_key: str | None) -> Any:
    import boto3  # noqa: PLC0415 - optional dependency
    from botocore.config import Config  # noqa: PLC0415

    return boto3.client(
        "s3",
        endpoint_url=config.endpoint_url,
        region_name=config.region or "us-east-1",
        aws_access_key_id=config.access_key_id or None,
        aws_secret_access_key=secret_access_key or None,
        config=Config(s3={"addressing_style": "path" if config.path_style else "auto"}),
    )


def _list_boto3(
    config: S3WatchConfig, secret_access_key: str | None
) -> tuple[list[WatchedObject], bool]:
    client = _boto3_client(config, secret_access_key)
    found: list[WatchedObject] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": config.bucket, "Prefix": config.prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for item in page.get("Contents", []):
            obj = WatchedObject(
                key=item["Key"],
                version=str(item.get("ETag", "")).strip('"'),
                size=int(item.get("Size", 0)),
                modified=item["LastModified"],
            )
            if obj.key.endswith("/") or not _matches(obj.name, config.suffixes):
                continue
            if len(found) >= MAX_LISTED:
                return found, True
            found.append(obj)
        if not page.get("IsTruncated"):
            return found, False
        token = page.get("NextContinuationToken")


def _bucket_base(config: S3WatchConfig) -> tuple[str, str]:
    """(scheme://host, path prefix) for the bucket."""
    if config.endpoint_url:
        parts = urlsplit(config.endpoint_url)
        base_path = parts.path.rstrip("/")
        if config.path_style:
            return f"{parts.scheme}://{parts.netloc}", f"{base_path}/{config.bucket}"
        return f"{parts.scheme}://{config.bucket}.{parts.netloc}", base_path
    region = config.region or "us-east-1"
    return f"https://{config.bucket}.s3.{region}.amazonaws.com", ""


def _object_url(config: S3WatchConfig, key: str) -> tuple[str, str, str]:
    origin, base_path = _bucket_base(config)
    path = f"{base_path}/{quote(key, safe='/-_.~')}"
    return origin + path, urlsplit(origin).netloc, path


def _list_sigv4(
    config: S3WatchConfig,
    secret_access_key: str | None,
    transport: httpx.BaseTransport | None,
) -> tuple[list[WatchedObject], bool]:
    origin, base_path = _bucket_base(config)
    host = urlsplit(origin).netloc
    path = base_path or "/"
    found: list[WatchedObject] = []
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": config.prefix}
        if token:
            query["continuation-token"] = token
        response = _signed_get(
            config, secret_access_key, origin + path, host, path, query, transport
        )
        # The operator-configured endpoint; expat resolves no external entities.
        root = ET.fromstring(response.content)  # noqa: S314
        for item in root.findall(f"{_S3_NS}Contents"):
            key = item.findtext(f"{_S3_NS}Key") or ""
            modified = item.findtext(f"{_S3_NS}LastModified") or ""
            obj = WatchedObject(
                key=key,
                version=(item.findtext(f"{_S3_NS}ETag") or "").strip('"'),
                size=int(item.findtext(f"{_S3_NS}Size") or 0),
                modified=dt.datetime.fromisoformat(modified.replace("Z", "+00:00")),
            )
            if key.endswith("/") or not _matches(obj.name, config.suffixes):
                continue
            if len(found) >= MAX_LISTED:
                return found, True
            found.append(obj)
        if (root.findtext(f"{_S3_NS}IsTruncated") or "false").lower() != "true":
            return found, False
        token = root.findtext(f"{_S3_NS}NextContinuationToken")
        if not token:
            return found, False


def _signed_get(
    config: S3WatchConfig,
    secret_access_key: str | None,
    url: str,
    host: str,
    path: str,
    query: dict[str, str],
    transport: httpx.BaseTransport | None,
    *,
    now: dt.datetime | None = None,
    extra_headers: dict[str, str] | None = None,
) -> httpx.Response:
    headers = sigv4_headers(
        method="GET",
        host=host,
        path=path,
        query=query,
        region=config.region or "us-east-1",
        access_key_id=config.access_key_id,
        secret_access_key=secret_access_key or "",
        now=now,
    )
    if query:
        url = f"{url}?{canonical_query(query)}"
    client = (
        httpx.Client(transport=transport, timeout=30.0)
        if transport is not None
        else egress.sync_client(30.0)
    )
    with client:
        response = client.get(url, headers={**headers, **(extra_headers or {})})
    if 300 <= response.status_code < 400:
        raise WatchError(
            f"HTTP {response.status_code}: the endpoint redirects to "
            f"{egress.redirect_target(response)}; redirects are not followed"
        )
    if response.status_code >= 400:
        code = ""
        with contextlib.suppress(ET.ParseError):
            code = ET.fromstring(response.content).findtext("Code") or ""  # noqa: S314
        raise WatchError(f"HTTP {response.status_code} {code}".strip())
    return response


def canonical_query(query: dict[str, str]) -> str:
    return "&".join(
        f"{quote(k, safe='-_.~')}={quote(v, safe='-_.~')}" for k, v in sorted(query.items())
    )


def sigv4_headers(
    *,
    method: str,
    host: str,
    path: str,
    query: dict[str, str],
    region: str,
    access_key_id: str,
    secret_access_key: str,
    now: dt.datetime | None = None,
    service: str = "s3",
) -> dict[str, str]:
    """SigV4 headers for a request with an empty body; unsigned when no key id is set."""
    stamp = (now or dt.datetime.now(dt.UTC)).strftime("%Y%m%dT%H%M%SZ")
    payload_hash = hashlib.sha256(b"").hexdigest()
    headers = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": stamp}
    if not access_key_id:
        return {k: v for k, v in headers.items() if k != "host"}
    signed_headers = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    canonical_request = "\n".join(
        [
            method,
            path or "/",
            canonical_query(query),
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    scope = f"{stamp[:8]}/{region}/{service}/aws4_request"
    to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            stamp,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )
    key = f"AWS4{secret_access_key}".encode()
    for part in (stamp[:8], region, service, "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return {
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": stamp,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key_id}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
