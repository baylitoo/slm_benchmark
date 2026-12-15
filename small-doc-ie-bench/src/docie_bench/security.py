from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, Header, HTTPException, Request, UploadFile

from docie_bench.settings import get_settings
from docie_bench.studio_session import TOKEN_PREFIX as STUDIO_SESSION_PREFIX
from docie_bench.studio_session import verify as verify_studio_session

logger = logging.getLogger(__name__)

MIME_BY_SUFFIX = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
GENERIC_MIME_TYPES = {"", "application/octet-stream", "binary/octet-stream"}


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    authenticated: bool
    # Which Studio-issued key authenticated this request (ApiKeyRecord.id), so
    # the usage ledger can attribute it. None for an env-configured API_KEYS
    # key and for anonymous traffic -- neither has a key row to point at.
    api_key_id: str | None = None
    # True when the caller proved a company sign-in (studio_session.verify).
    # May manage keys, but only its own -- the routes filter by tenant_id. Kept
    # distinct from ``operator`` so "everyone can issue keys" never silently
    # becomes "everyone can revoke everyone's keys".
    studio_user: bool = False
    # True only for the env-configured API_KEYS tier, which may MANAGE keys.
    # Studio-ISSUED keys are the client tier: they call the serving surfaces
    # and must not be able to mint more keys (otherwise revoking a leaked key
    # is pointless -- it could have issued itself a successor). Unscoped, so
    # distinct from ``studio_user`` above.
    operator: bool = False


def sees_all_tenants(tenant: TenantContext) -> bool:
    """Operators, signed-in Studio users and an auth-disabled stack see every
    tenant's agent runs and their reviews. A Studio-issued client key sees its
    own tenant only."""
    return tenant.operator or tenant.studio_user or not tenant.authenticated


def parse_api_keys(raw: str) -> dict[str, str]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return {str(key): str(tenant) for key, tenant in parsed.items() if key and tenant}

    result: dict[str, str] = {}
    for item in raw.split(","):
        key, separator, tenant = item.strip().partition(":")
        if separator and key and tenant:
            result[key] = tenant
    return result


# Ceiling on distinct throttle buckets kept in memory. Anonymous buckets are
# keyed per client IP, and an attacker who can spoof source addresses (or churn
# through proxies) must not grow the dicts without bound.
_MAX_TRACKED_BUCKETS = 10_000


class TenantQuotaManager:
    def __init__(
        self,
        *,
        api_keys: dict[str, str],
        auth_required: bool,
        requests_per_window: int,
        read_requests_per_window: int | None = None,
        window_seconds: int,
        max_concurrent: int,
        anonymous_requests_per_window: int = 0,
        anonymous_max_concurrent: int = 0,
        auth_failure_requests_per_window: int = 0,
        issued_key_lookup: Callable[[str], tuple[str, str] | None] | None = None,
    ) -> None:
        self.api_keys = api_keys
        # Resolves a Studio-issued key to ``(tenant_id, api_key_id)``, or None.
        # An injection seam on purpose: it keeps the catalog lookup out of this
        # module (no storage import, unit-testable without a database) and lets
        # a deployment with no DATABASE_URL run on env keys alone by leaving it
        # None. Deliberately NOT cached -- see api_key_store.lookup_by_secret:
        # a revocation has to bite on the next request, on every replica.
        self._issued_key_lookup = issued_key_lookup
        self.auth_required = auth_required
        self.requests_per_window = requests_per_window
        # ``None`` preserves the old one-budget behaviour for direct callers;
        # the application factory always supplies the dedicated read limit.
        self.read_requests_per_window = (
            requests_per_window
            if read_requests_per_window is None
            else read_requests_per_window
        )
        self.window_seconds = window_seconds
        self.max_concurrent = max_concurrent
        # Anonymous (auth-off) callers get their OWN limits, bucketed per client
        # IP. Previously AUTH_REQUIRED=false zeroed the quotas entirely — one
        # env var silently disabled BOTH authentication AND throttling, so a
        # LAN-exposed dev instance had no request bounding at all.
        self.anonymous_requests_per_window = anonymous_requests_per_window
        self.anonymous_max_concurrent = anonymous_max_concurrent
        # #448: bucketed per client IP, checked BEFORE a bad/missing key can
        # even raise 401 -- a wrong key must not get an unlimited number of
        # free guesses just because it never reaches the (separate, post-auth)
        # tenant rate limiter below.
        self.auth_failure_requests_per_window = auth_failure_requests_per_window
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._concurrent: dict[str, int] = defaultdict(int)
        self._auth_failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def authenticate(
        self,
        api_key: str | None,
        client_host: str | None = None,
        *,
        now: float | None = None,
    ) -> TenantContext:
        if api_key:
            # Three credential kinds, in a deliberate order.
            #
            # 1. A Studio session token, identified by its own prefix. Checked
            #    first because it is self-describing: there is no reason to walk
            #    the operator keys with it, and no way for one to be confused
            #    with a key.
            if api_key.startswith(STUDIO_SESSION_PREFIX):
                login = verify_studio_session(api_key)
                if login is not None:
                    # tenant = the company login, so usage and key ownership
                    # are attributable to the person. ``studio_user`` rather
                    # than ``operator``: they may manage THEIR OWN keys (the
                    # Studio exists partly to issue them) but not everyone's,
                    # and the routes scope every read and write by tenant_id.
                    return TenantContext(
                        tenant_id=login, authenticated=True, studio_user=True
                    )
                # A prefixed-but-invalid token is a bad credential, not a key
                # to try elsewhere -- fall through to the 401 below.
            else:
                # 2. Env-configured keys: the OPERATOR tier, unscoped. They
                #    provision on behalf of others, so they see every key.
                for configured_key, tenant_id in self.api_keys.items():
                    if hmac.compare_digest(api_key, configured_key):
                        return TenantContext(
                            tenant_id=tenant_id, authenticated=True, operator=True
                        )
                # 3. Studio-issued keys (client tier). Checked last so an env
                #    key can never be shadowed by a database row, and injected
                #    rather than imported so this module stays free of storage
                #    imports (and unit-testable with no database).
                if self._issued_key_lookup is not None:
                    found = self._issued_key_lookup(api_key)
                    if found is not None:
                        tenant_id, key_id = found
                        return TenantContext(
                            tenant_id=tenant_id, authenticated=True, api_key_id=key_id
                        )
        if self.auth_required:
            # #449: this is the only trace a rejected auth attempt leaves
            # anywhere -- there was previously no way to detect or
            # reconstruct a brute-force/scanning attempt after the fact.
            logger.warning(
                "authentication failed",
                extra={"docie_client_host": client_host or "unknown"},
            )
            self._record_auth_failure(client_host, now=now)
            raise HTTPException(
                status_code=401,
                detail="A valid API key is required",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        # Per-IP bucket so one noisy client cannot starve the others and the
        # anonymous limits actually bound *someone* rather than one global pool.
        bucket = f"anon:{client_host}" if client_host else "anonymous"
        return TenantContext(tenant_id=bucket, authenticated=False)

    def _limits_for(
        self,
        context: TenantContext,
        quota: Literal["request", "read"],
    ) -> tuple[int, int]:
        if context.authenticated:
            rate = (
                self.read_requests_per_window
                if quota == "read"
                else self.requests_per_window
            )
            return rate, self.max_concurrent
        return self.anonymous_requests_per_window, self.anonymous_max_concurrent

    def acquire(
        self,
        context: TenantContext,
        *,
        quota: Literal["request", "read"] = "request",
        now: float | None = None,
    ) -> None:
        current = time.monotonic() if now is None else now
        requests_per_window, max_concurrent = self._limits_for(context, quota)
        with self._lock:
            self._prune_locked()
            # Separate histories are the essential boundary: Studio polling
            # must not consume (or be blocked by) the inference/mutation budget.
            rate_bucket = f"{context.tenant_id}:{quota}"
            requests = self._requests[rate_bucket]
            cutoff = current - self.window_seconds
            while requests and requests[0] <= cutoff:
                requests.popleft()
            if (
                max_concurrent > 0
                and self._concurrent[context.tenant_id] >= max_concurrent
            ):
                logger.warning(
                    "tenant concurrency limit exceeded",
                    extra={
                        "docie_tenant_id": context.tenant_id,
                        "docie_quota": quota,
                    },
                )
                raise HTTPException(status_code=429, detail="Tenant concurrency limit exceeded")
            if requests_per_window > 0 and len(requests) >= requests_per_window:
                logger.warning(
                    "tenant rate limit exceeded",
                    extra={
                        "docie_tenant_id": context.tenant_id,
                        "docie_quota": quota,
                    },
                )
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Tenant read request rate limit exceeded"
                        if quota == "read"
                        else "Tenant request rate limit exceeded"
                    ),
                    headers={"Retry-After": str(self.window_seconds)},
                )
            requests.append(current)
            self._concurrent[context.tenant_id] += 1

    def _record_auth_failure(self, client_host: str | None, *, now: float | None = None) -> None:
        """Raise 429 once a client IP has failed auth too many times within
        the window -- checked BEFORE the caller's 401 (a rejected attempt
        must never be free to retry unboundedly), and entirely separate from
        the post-auth per-tenant limiter, which a bad key never reaches."""
        if self.auth_failure_requests_per_window <= 0:
            return
        bucket_key = client_host or "unknown"
        now = time.monotonic() if now is None else now
        with self._lock:
            self._prune_locked()
            failures = self._auth_failures[bucket_key]
            cutoff = now - self.window_seconds
            while failures and failures[0] <= cutoff:
                failures.popleft()
            if len(failures) >= self.auth_failure_requests_per_window:
                logger.warning(
                    "auth failure rate limit exceeded -- possible brute-force attempt",
                    extra={
                        "docie_client_host": bucket_key,
                        "docie_failure_count": len(failures),
                    },
                )
                raise HTTPException(
                    status_code=429,
                    detail="Too many failed authentication attempts",
                    headers={"Retry-After": str(self.window_seconds)},
                )
            failures.append(now)

    def _prune_locked(self) -> None:
        """Bound the bucket dicts (caller holds the lock).

        Drops empty/idle buckets first; a pathological flood of DISTINCT
        source addresses then falls back to clearing request history (never
        the in-flight concurrency counts, which must stay balanced for
        ``release``).
        """
        if len(self._auth_failures) >= _MAX_TRACKED_BUCKETS:
            for key in [k for k, q in self._auth_failures.items() if not q]:
                del self._auth_failures[key]
            while len(self._auth_failures) >= _MAX_TRACKED_BUCKETS:
                self._auth_failures.pop(next(iter(self._auth_failures)))
        if len(self._requests) < _MAX_TRACKED_BUCKETS:
            return
        for key in [k for k, q in self._requests.items() if not q]:
            del self._requests[key]
        while len(self._requests) >= _MAX_TRACKED_BUCKETS:
            self._requests.pop(next(iter(self._requests)))

    def release(self, context: TenantContext) -> None:
        with self._lock:
            self._concurrent[context.tenant_id] = max(
                0, self._concurrent[context.tenant_id] - 1
            )


def detect_mime_type(data: bytes) -> str | None:
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if b"\x00" not in data[:8192]:
        try:
            data[:8192].decode("utf-8")
        except UnicodeDecodeError:
            return None
        return "text/plain"
    return None


async def read_validated_upload(
    file: UploadFile,
    *,
    max_bytes: int,
    allowed_mime_types: set[str],
) -> tuple[bytes, str, str]:
    suffix = Path(file.filename or "upload.bin").suffix.lower()
    expected_mime = MIME_BY_SUFFIX.get(suffix)
    if expected_mime is None:
        raise HTTPException(status_code=415, detail=f"Unsupported file suffix: {suffix}")
    if expected_mime not in allowed_mime_types:
        raise HTTPException(status_code=415, detail=f"File type is disabled: {expected_mime}")

    chunks: list[bytes] = []
    size = 0
    while chunk := await file.read(min(1024 * 1024, max_bytes + 1)):
        size += len(chunk)
        if size > max_bytes:
            raise HTTPException(status_code=413, detail=f"File too large. Max {max_bytes} bytes")
        chunks.append(chunk)
    data = b"".join(chunks)
    detected_mime = detect_mime_type(data)
    if detected_mime != expected_mime:
        raise HTTPException(
            status_code=415,
            detail=f"File content does not match its suffix; detected {detected_mime or 'unknown'}",
        )
    claimed_mime = (file.content_type or "").lower()
    if claimed_mime not in GENERIC_MIME_TYPES and claimed_mime != detected_mime:
        raise HTTPException(
            status_code=415, detail="Declared content type does not match file content"
        )
    return data, suffix, detected_mime


def redact_fields(value: Any, field_names: set[str], replacement: str = "[REDACTED]") -> Any:
    if not field_names:
        return value
    if isinstance(value, dict):
        return {
            key: (
                replacement
                if key in field_names
                else redact_fields(item, field_names, replacement)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_fields(item, field_names, replacement) for item in value]
    return value


@lru_cache(maxsize=1)
def get_quota_manager() -> TenantQuotaManager:
    """Process-wide tenant quota manager, built once from settings.

    Single source of truth so every router enforces the same auth + rate limit.
    NOTE: state is per-process; horizontal scale needs a shared store (review H4).
    Tests that toggle auth_required/api_keys must call get_quota_manager.cache_clear()
    (and get_settings.cache_clear()).
    """
    settings = get_settings()
    # Auth and throttling are DECOUPLED. AUTH_REQUIRED=false used to zero the
    # quotas too — one env var silently disabled both. Anonymous callers now
    # keep their own (generous — the Studio UI is chatty: auto-refresh +
    # realtime-token + polling) per-client-IP limits, so a LAN-exposed dev
    # instance is still bounded. Authenticated tenants keep the configured
    # per-tenant quotas exactly as before.
    return TenantQuotaManager(
        api_keys=parse_api_keys(settings.api_keys.get_secret_value()),
        auth_required=settings.auth_required,
        requests_per_window=settings.rate_limit_requests,
        read_requests_per_window=settings.tenant_read_rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
        max_concurrent=settings.tenant_max_concurrent_requests,
        anonymous_requests_per_window=settings.anonymous_rate_limit_requests,
        anonymous_max_concurrent=settings.anonymous_max_concurrent_requests,
        auth_failure_requests_per_window=settings.auth_failure_rate_limit_requests,
        issued_key_lookup=_issued_key_lookup,
    )


def _issued_key_lookup(api_key: str) -> tuple[str, str] | None:
    """Resolve a Studio-issued key, or None when the catalog is unavailable.

    Imported lazily so ``security`` keeps no module-level storage dependency:
    the CLI, the tests and any deployment without ``DATABASE_URL`` must be able
    to import this module (and run on env keys alone) without SQLAlchemy or a
    database being reachable.
    """
    try:
        from docie_bench.studio.api_key_store import lookup_by_secret
    except Exception:  # noqa: BLE001 - storage extra absent; env keys still work
        return None
    return lookup_by_secret(api_key)


#: Lets an operator-tier key act as another tenant (workflow runs call the API
#: for the tenant that started them), so quota, audit and usage land on it.
ON_BEHALF_OF_HEADER = "x-docie-on-behalf-of"


def _delegated(context: TenantContext, tenant_id: str | None) -> TenantContext:
    """The delegated tenant's context, without operator rights; only operator keys
    may delegate, and the header is ignored for any other caller."""
    tenant_id = (tenant_id or "").strip()
    if not tenant_id or not context.operator or tenant_id == context.tenant_id:
        return context
    return TenantContext(tenant_id=tenant_id[:128], authenticated=True)


async def tenant_guard(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
) -> AsyncIterator[TenantContext]:
    """FastAPI dependency: authenticate the caller, then bound per-tenant quota."""
    manager = get_quota_manager()
    client_host = request.client.host if request.client else None
    context = manager.authenticate(x_api_key, client_host)
    context = _delegated(context, request.headers.get(ON_BEHALF_OF_HEADER))
    # Safe control-plane reads and polling use a deliberately larger, separate
    # budget. Authentication and concurrency limits still apply to all methods.
    quota = "read" if request.method in {"GET", "HEAD", "OPTIONS"} else "request"
    manager.acquire(context, quota=quota)
    try:
        yield context
    finally:
        manager.release(context)


TenantDependency = Annotated[TenantContext, Depends(tenant_guard)]
