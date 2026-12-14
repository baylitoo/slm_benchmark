"""Egress policy for gateway upstreams (SSRF guard).

Operator-only configuration (environment, never tenant-editable):

- ``DOCIE_GATEWAY_ALLOWED_HOSTS``: comma-separated public hosts beyond the
  built-in providers; ``*.example.com`` matches subdomains.
- ``DOCIE_GATEWAY_ALLOWED_CIDRS``: comma-separated private ranges a host may
  resolve into (e.g. an in-cluster model server). Suffix an entry with
  ``;http`` to also allow plain HTTP to it. Loopback, link-local (cloud
  metadata) and unspecified addresses stay refused even when listed.

A URL is resolved once, validated, and the connection is pinned to the
validated address (:class:`PinnedTransport`), so a DNS answer that changes
between the check and the connect cannot redirect the request.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass
from fnmatch import fnmatchcase
from urllib.parse import urlsplit

import httpx

BUILTIN_HOSTS = frozenset({"api.openai.com", "api.anthropic.com", "api.mistral.ai"})
ALLOWLIST_ENV = "DOCIE_GATEWAY_ALLOWED_HOSTS"
CIDRS_ENV = "DOCIE_GATEWAY_ALLOWED_CIDRS"

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IpNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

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
    """The upstream URL may not be called."""


@dataclass(frozen=True)
class AllowedCidr:
    network: IpNetwork
    http: bool = False


@dataclass(frozen=True)
class Destination:
    """A validated upstream: connect to ``address``, present ``host``."""

    host: str
    address: str
    scheme: str


def allowed_patterns() -> list[str]:
    raw = os.environ.get(ALLOWLIST_ENV, "")
    return [p.strip().lower().rstrip(".") for p in raw.split(",") if p.strip()]


def allowed_cidrs() -> list[AllowedCidr]:
    out: list[AllowedCidr] = []
    for item in os.environ.get(CIDRS_ENV, "").split(","):
        cidr, _, flag = item.strip().partition(";")
        if not cidr:
            continue
        try:
            network = ipaddress.ip_network(cidr.strip(), strict=False)
        except ValueError as exc:
            raise EgressError(f"invalid {CIDRS_ENV} entry {item.strip()!r}") from exc
        out.append(AllowedCidr(network, flag.strip().lower() == "http"))
    return out


def host_allowed(host: str, patterns: list[str] | None = None) -> bool:
    host = host.lower().rstrip(".")
    if host in BUILTIN_HOSTS:
        return True
    for pattern in allowed_patterns() if patterns is None else patterns:
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and fnmatchcase(host, pattern):
                return True
        elif host == pattern:
            return True
    return False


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
        raise EgressError(f"cannot resolve upstream host {host!r}") from exc
    return [ipaddress.ip_address(str(info[4][0]).split("%")[0]) for info in infos]


def _cidr_for(address: IpAddress, cidrs: list[AllowedCidr]) -> AllowedCidr | None:
    address = _unmapped(address)
    for cidr in cidrs:
        if address.version == cidr.network.version and address in cidr.network:
            return cidr
    return None


def check_url(url: str) -> Destination:
    """Resolve and validate ``url``; raise :class:`EgressError` if refused."""
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http"):
        raise EgressError("upstream base_url must use https")
    if parts.username or parts.password:
        raise EgressError("upstream base_url must not embed credentials")
    host = (parts.hostname or "").lower()
    if not host:
        raise EgressError("upstream base_url has no host")

    addresses = resolve(host)
    if not addresses:
        raise EgressError(f"host {host!r} does not resolve")
    cidrs = allowed_cidrs()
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
                    f"not listed in {CIDRS_ENV}"
                )
            private.append(cidr)
        else:
            public = True
    if public and not host_allowed(host):
        raise EgressError(
            f"host {host!r} is not an allowed upstream; an operator must add it to {ALLOWLIST_ENV}"
        )
    if parts.scheme == "http" and (public or not all(c.http for c in private)):
        raise EgressError(
            f"upstream base_url must use https (plain http needs a ';http' {CIDRS_ENV} entry)"
        )
    return Destination(host=host, address=str(addresses[0]), scheme=parts.scheme)


class PinnedTransport(httpx.AsyncBaseTransport):
    """Sends every request to the validated address. The ``Host`` header set
    when the request was built and the TLS server name keep the original
    host, so certificates still verify and DNS is never consulted again."""

    def __init__(self, inner: httpx.AsyncBaseTransport, destination: Destination) -> None:
        self._inner = inner
        self._destination = destination

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host.lower() != self._destination.host:
            raise httpx.ConnectError(
                "request host differs from the pinned upstream", request=request
            )
        request.url = request.url.copy_with(host=self._destination.address)
        request.extensions = {**request.extensions, "sni_hostname": self._destination.host}
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()
