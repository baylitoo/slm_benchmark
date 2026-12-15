"""Egress policy for outbound calls whose target a tenant can set (SSRF guard).

Operator-only configuration (environment, never tenant-editable):

- ``DOCIE_EGRESS_ALLOWED_HOSTS``: comma-separated public hosts; ``*.example.com``
  matches subdomains. Unset, any public host may be called; set, only these.
  It never opens a private address: only a CIDR entry does.
- ``DOCIE_EGRESS_ALLOWED_CIDRS``: comma-separated private ranges a host may
  resolve into (an in-cluster object store, an internal mail relay). Suffix an
  entry with ``;http`` to also allow plain HTTP to it. Loopback, link-local
  (cloud metadata), multicast and unspecified addresses stay refused even when
  listed.

A host is resolved once, every address is validated, and the connection is
pinned to the validated address (:class:`GuardedTransport`,
:class:`PinnedTransport`, :func:`smtp_connection`, :func:`imap_connection`), so
a DNS answer that changes between the check and the connect cannot redirect the
request. Clients built here never follow redirects.
"""

from __future__ import annotations

import asyncio
import imaplib
import ipaddress
import os
import smtplib
import socket
import ssl
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import urlsplit

import httpx

HOSTS_ENV = "DOCIE_EGRESS_ALLOWED_HOSTS"
CIDRS_ENV = "DOCIE_EGRESS_ALLOWED_CIDRS"

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IpNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
Resolver = Callable[[str], list[IpAddress]]

# Never reachable, whatever the operator lists.
_ALWAYS_BLOCKED = (
    ipaddress.ip_network("169.254.0.0/16"),  # link-local, cloud metadata
    ipaddress.ip_network("fd00:ec2::/64"),  # AWS IPv6 metadata
    ipaddress.ip_network("fe80::/10"),
)
# Ranges ``ipaddress`` does not flag as private on every Python version.
_NON_PUBLIC = (
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("198.18.0.0/15"),
)


class EgressError(ValueError):
    """The destination may not be called."""


@dataclass(frozen=True)
class AllowedCidr:
    network: IpNetwork
    http: bool = False


@dataclass(frozen=True)
class Destination:
    """A validated target: connect to ``address`` (or, when it cannot be
    reached, another of the validated ``addresses``), present ``host``."""

    host: str
    address: str
    scheme: str
    addresses: tuple[str, ...] = ()

    @property
    def candidates(self) -> tuple[str, ...]:
        return self.addresses or (self.address,)


@dataclass(frozen=True)
class Policy:
    """Which hosts a caller-supplied target may name.

    ``require_listed`` refuses every public host that is neither built in nor
    in a ``host_envs`` variable; without it an empty list means any public host.
    The first name of ``host_envs`` / ``cidr_envs`` is the one error messages
    tell the operator to set.
    """

    host_envs: tuple[str, ...] = (HOSTS_ENV,)
    cidr_envs: tuple[str, ...] = (CIDRS_ENV,)
    builtin_hosts: frozenset[str] = frozenset()
    require_listed: bool = False
    url_label: str = "URL"
    host_label: str = "destination"


DEFAULT_POLICY = Policy()


def allowed_patterns(policy: Policy = DEFAULT_POLICY) -> list[str]:
    raw = ",".join(os.environ.get(name, "") for name in policy.host_envs)
    return [p.strip().lower().rstrip(".") for p in raw.split(",") if p.strip()]


def allowed_cidrs(policy: Policy = DEFAULT_POLICY) -> list[AllowedCidr]:
    out: list[AllowedCidr] = []
    for name in policy.cidr_envs:
        for item in os.environ.get(name, "").split(","):
            cidr, _, flag = item.strip().partition(";")
            if not cidr:
                continue
            try:
                network = ipaddress.ip_network(cidr.strip(), strict=False)
            except ValueError as exc:
                raise EgressError(f"invalid {name} entry {item.strip()!r}") from exc
            out.append(AllowedCidr(network, flag.strip().lower() == "http"))
    return out


def host_matches(host: str, patterns: list[str]) -> bool:
    host = host.lower().rstrip(".")
    for pattern in patterns:
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and fnmatchcase(host, pattern):
                return True
        elif host == pattern:
            return True
    return False


def host_allowed(host: str, policy: Policy = DEFAULT_POLICY) -> bool:
    """Whether a public ``host`` may be called under ``policy``."""
    host = host.lower().rstrip(".")
    if host in policy.builtin_hosts:
        return True
    patterns = allowed_patterns(policy)
    if not patterns and not policy.require_listed:
        return True
    return host_matches(host, patterns)


def _unmapped(address: IpAddress) -> IpAddress:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def always_blocked(address: IpAddress) -> bool:
    address = _unmapped(address)
    return (
        address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or address.is_multicast
        or any(address in network for network in _ALWAYS_BLOCKED)
    )


def blocked_address(address: IpAddress) -> bool:
    """Not a public address (private, reserved, CGNAT, or always blocked)."""
    address = _unmapped(address)
    return (
        always_blocked(address)
        or address.is_private
        or address.is_reserved
        or any(address in network for network in _NON_PUBLIC)
    )


def resolve(host: str) -> list[IpAddress]:
    """All addresses ``host`` resolves to (a literal IP resolves to itself)."""
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise EgressError(f"cannot resolve host {host!r}") from exc
    return [ipaddress.ip_address(str(info[4][0]).split("%")[0]) for info in infos]


def _cidr_for(address: IpAddress, cidrs: list[AllowedCidr]) -> AllowedCidr | None:
    address = _unmapped(address)
    for cidr in cidrs:
        if address.version == cidr.network.version and address in cidr.network:
            return cidr
    return None


def _validate(
    host: str, scheme: str, policy: Policy, resolver: Resolver | None
) -> Destination:
    host = host.strip().lower().strip("[]").rstrip(".")
    if not host:
        raise EgressError(f"{policy.url_label} has no host")
    # ``resolve`` is looked up at call time so tests can replace it.
    addresses = (resolver or resolve)(host)
    if not addresses:
        raise EgressError(f"host {host!r} does not resolve")
    cidrs = allowed_cidrs(policy)
    private: list[AllowedCidr] = []
    public = False
    for address in addresses:
        if always_blocked(address):
            raise EgressError(f"host {host!r} resolves to a loopback or link-local address")
        if blocked_address(address):
            cidr = _cidr_for(address, cidrs)
            if cidr is None:
                raise EgressError(
                    f"host {host!r} resolves to a private or reserved address "
                    f"not listed in {policy.cidr_envs[0]}"
                )
            private.append(cidr)
        else:
            public = True
    if public and not host_allowed(host, policy):
        raise EgressError(
            f"host {host!r} is not an allowed {policy.host_label}; "
            f"an operator must add it to {policy.host_envs[0]}"
        )
    if scheme == "http" and (public or not all(c.http for c in private)):
        raise EgressError(
            f"{policy.url_label} must use https "
            f"(plain http needs a ';http' {policy.cidr_envs[0]} entry)"
        )
    validated = tuple(dict.fromkeys(str(_unmapped(address)) for address in addresses))
    return Destination(host=host, address=validated[0], scheme=scheme, addresses=validated)


def check_url(
    url: str, policy: Policy = DEFAULT_POLICY, *, resolver: Resolver | None = None
) -> Destination:
    """Resolve and validate an http(s) ``url``; raise :class:`EgressError` if refused."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
    except ValueError as exc:
        raise EgressError(f"{policy.url_label} is not a valid URL") from exc
    if parts.scheme not in ("https", "http"):
        raise EgressError(f"{policy.url_label} must use https")
    if parts.username or parts.password:
        raise EgressError(f"{policy.url_label} must not embed credentials")
    return _validate(host, parts.scheme, policy, resolver)


def check_host(
    host: str, policy: Policy = DEFAULT_POLICY, *, resolver: Resolver | None = None
) -> Destination:
    """The same host and address rules for a non-HTTP target (SMTP, IMAP)."""
    return _validate(host, "tcp", policy, resolver)


async def acheck_url(url: str, policy: Policy = DEFAULT_POLICY) -> Destination:
    return await asyncio.to_thread(check_url, url, policy)


_UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout)


def _pin(request: httpx.Request, destination: Destination, address: str) -> None:
    """Point ``request`` at a validated address; ``Host`` and SNI keep the name."""
    request.url = request.url.copy_with(host=address)
    request.extensions = {**request.extensions, "sni_hostname": destination.host}


def _same_host(request: httpx.Request, destination: Destination) -> None:
    if request.url.host.lower().rstrip(".") != destination.host:
        raise httpx.ConnectError(
            "request host differs from the pinned destination", request=request
        )


async def _send_pinned(
    inner: httpx.AsyncBaseTransport, request: httpx.Request, destination: Destination
) -> httpx.Response:
    """Try each validated address in turn; nothing is sent before a connection
    exists, so an unreachable address is safe to skip. DNS is not asked again."""
    _same_host(request, destination)
    candidates = destination.candidates
    for address in candidates[:-1]:
        _pin(request, destination, address)
        try:
            return await inner.handle_async_request(request)
        except _UNREACHABLE:
            continue
    _pin(request, destination, candidates[-1])
    return await inner.handle_async_request(request)


def _send_pinned_sync(
    inner: httpx.BaseTransport, request: httpx.Request, destination: Destination
) -> httpx.Response:
    _same_host(request, destination)
    candidates = destination.candidates
    for address in candidates[:-1]:
        _pin(request, destination, address)
        try:
            return inner.handle_request(request)
        except _UNREACHABLE:
            continue
    _pin(request, destination, candidates[-1])
    return inner.handle_request(request)


def _connect_any(addresses: tuple[str, ...], port: int, timeout: float | None) -> socket.socket:
    """A TCP connection to the first validated address that accepts one."""
    for address in addresses[:-1]:
        try:
            return socket.create_connection((address, port), timeout)
        except OSError:
            continue
    return socket.create_connection((addresses[-1], port), timeout)


class PinnedTransport(httpx.AsyncBaseTransport):
    """Sends every request to one validated address. The ``Host`` header set
    when the request was built and the TLS server name keep the original
    host, so certificates still verify and DNS is never consulted again."""

    def __init__(self, inner: httpx.AsyncBaseTransport, destination: Destination) -> None:
        self._inner = inner
        self._destination = destination

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await _send_pinned(self._inner, request, self._destination)

    async def aclose(self) -> None:
        await self._inner.aclose()


class GuardedTransport(httpx.AsyncBaseTransport):
    """Validates the target of every request, then connects to the address it
    validated. A redirect hop, if a client ever followed one, is validated too."""

    def __init__(
        self, inner: httpx.AsyncBaseTransport, policy: Policy = DEFAULT_POLICY
    ) -> None:
        self._inner = inner
        self._policy = policy

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            destination = await asyncio.to_thread(check_url, str(request.url), self._policy)
        except EgressError as exc:
            raise httpx.ConnectError(f"egress refused: {exc}", request=request) from exc
        return await _send_pinned(self._inner, request, destination)

    async def aclose(self) -> None:
        await self._inner.aclose()


class SyncGuardedTransport(httpx.BaseTransport):
    """:class:`GuardedTransport` for a blocking ``httpx.Client``."""

    def __init__(self, inner: httpx.BaseTransport, policy: Policy = DEFAULT_POLICY) -> None:
        self._inner = inner
        self._policy = policy

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            destination = check_url(str(request.url), self._policy)
        except EgressError as exc:
            raise httpx.ConnectError(f"egress refused: {exc}", request=request) from exc
        return _send_pinned_sync(self._inner, request, destination)

    def close(self) -> None:
        self._inner.close()


_async_inner: httpx.AsyncBaseTransport | None = None
_sync_inner: httpx.BaseTransport | None = None


def configure_http_transports(
    async_transport: httpx.AsyncBaseTransport | None = None,
    sync_transport: httpx.BaseTransport | None = None,
) -> None:
    """Test seam: the transports the guarded clients send through."""
    global _async_inner, _sync_inner
    _async_inner = async_transport
    _sync_inner = sync_transport


def async_client(
    timeout: httpx.Timeout | float, policy: Policy = DEFAULT_POLICY
) -> httpx.AsyncClient:
    """A client for caller-supplied URLs: validated, pinned, no redirects."""
    inner = _async_inner or httpx.AsyncHTTPTransport()
    return httpx.AsyncClient(
        timeout=timeout, transport=GuardedTransport(inner, policy), follow_redirects=False
    )


def sync_client(timeout: httpx.Timeout | float, policy: Policy = DEFAULT_POLICY) -> httpx.Client:
    inner = _sync_inner or httpx.HTTPTransport()
    return httpx.Client(
        timeout=timeout, transport=SyncGuardedTransport(inner, policy), follow_redirects=False
    )


class BodyTooLargeError(Exception):
    """A response body went past the caller's byte limit."""


async def read_capped(response: httpx.Response, limit: int) -> bytes:
    """The decoded body of a streamed ``response``, at most ``limit`` bytes."""
    declared = response.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise BodyTooLargeError
    chunks: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > limit:
            raise BodyTooLargeError
        chunks.append(chunk)
    return b"".join(chunks)


def redirect_target(response: httpx.Response) -> str:
    """Host a 3xx points at, for an error message (never the full URL)."""
    location = response.headers.get("location", "")
    try:
        return urlsplit(location).hostname or "a relative path"
    except ValueError:
        return "an unreadable location"


class _PinnedSMTP(smtplib.SMTP):
    pinned: tuple[str, ...] = ()

    def _get_socket(self, host: str, port: int, timeout: float) -> Any:
        return _connect_any(self.pinned, port, timeout)


class _PinnedSMTPSSL(smtplib.SMTP_SSL):
    pinned: tuple[str, ...] = ()

    def _get_socket(self, host: str, port: int, timeout: float) -> Any:
        sock = _connect_any(self.pinned, port, timeout)
        return self.context.wrap_socket(sock, server_hostname=self._host)  # type: ignore[attr-defined]


def smtp_connection(
    host: str,
    port: int,
    *,
    implicit_tls: bool,
    timeout: float,
    policy: Policy = DEFAULT_POLICY,
) -> smtplib.SMTP:
    """Connect to a validated address of ``host``; TLS still verifies ``host``."""
    destination = check_host(host, policy)
    smtp: _PinnedSMTP | _PinnedSMTPSSL
    if implicit_tls:
        smtp = _PinnedSMTPSSL(timeout=timeout, context=ssl.create_default_context())
    else:
        smtp = _PinnedSMTP(timeout=timeout)
    smtp.pinned = destination.candidates
    # The name STARTTLS and implicit TLS verify: ``connect`` only records it
    # on recent Python versions.
    smtp._host = destination.host  # type: ignore[union-attr]
    code, message = smtp.connect(destination.host, port)
    if code != 220:
        smtp.close()
        raise smtplib.SMTPConnectError(code, message)
    return smtp


class _PinnedIMAP(imaplib.IMAP4):
    pinned: tuple[str, ...] = ()

    def _create_socket(self, timeout: float | None) -> Any:
        return _connect_any(self.pinned, self.port, timeout)


class _PinnedIMAPSSL(imaplib.IMAP4_SSL):
    pinned: tuple[str, ...] = ()

    def _create_socket(self, timeout: float | None) -> Any:
        sock = _connect_any(self.pinned, self.port, timeout)
        return self.ssl_context.wrap_socket(sock, server_hostname=self.host)


def imap_connection(
    host: str,
    port: int,
    *,
    implicit_tls: bool,
    timeout: float,
    policy: Policy = DEFAULT_POLICY,
) -> imaplib.IMAP4:
    """Connect to a validated address of ``host``; TLS still verifies ``host``.
    Without ``implicit_tls`` the caller must issue STARTTLS."""
    destination = check_host(host, policy)
    # The pin is a class attribute of a one-off subclass: the socket is opened
    # inside ``__init__``, before an instance attribute could be set.
    pin = {"pinned": destination.candidates}
    if implicit_tls:
        tls: type[_PinnedIMAPSSL] = type("_PinnedIMAPSSL", (_PinnedIMAPSSL,), pin)
        return tls(
            destination.host, port, ssl_context=ssl.create_default_context(), timeout=timeout
        )
    plain: type[_PinnedIMAP] = type("_PinnedIMAP", (_PinnedIMAP,), pin)
    return plain(destination.host, port, timeout=timeout)
