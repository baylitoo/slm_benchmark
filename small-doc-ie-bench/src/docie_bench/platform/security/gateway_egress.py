"""Egress policy for gateway upstreams (SSRF guard).

An upstream ``base_url`` must be https. The built-in provider hosts are
always allowed; any other host must match ``DOCIE_GATEWAY_ALLOWED_HOSTS``
(comma-separated, ``*.example.com`` matches subdomains) and resolve only to
public addresses. The check runs when an upstream is saved and again before
every forward, so a DNS answer that changed since the save is caught.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from fnmatch import fnmatchcase
from urllib.parse import urlsplit

BUILTIN_HOSTS = frozenset({"api.openai.com", "api.anthropic.com", "api.mistral.ai"})
ALLOWLIST_ENV = "DOCIE_GATEWAY_ALLOWED_HOSTS"

# Ranges ``ipaddress`` does not flag as private on every Python version.
_BLOCKED_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("fd00:ec2::/32"),  # AWS IPv6 metadata
)

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class EgressError(ValueError):
    """The upstream URL may not be called."""


def allowed_patterns() -> list[str]:
    raw = os.environ.get(ALLOWLIST_ENV, "")
    return [p.strip().lower().rstrip(".") for p in raw.split(",") if p.strip()]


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


def blocked_address(address: IpAddress) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
        or any(address in network for network in _BLOCKED_NETWORKS)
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


def check_url(url: str) -> str:
    """Raise :class:`EgressError` unless ``url`` may be called; returns the host."""
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise EgressError("upstream base_url must use https")
    if parts.username or parts.password:
        raise EgressError("upstream base_url must not embed credentials")
    host = (parts.hostname or "").lower()
    if not host:
        raise EgressError("upstream base_url has no host")
    if host in BUILTIN_HOSTS:
        return host
    if not host_allowed(host):
        raise EgressError(
            f"host {host!r} is not an allowed upstream; an operator must add it to {ALLOWLIST_ENV}"
        )
    addresses = resolve(host)
    if not addresses or any(blocked_address(a) for a in addresses):
        raise EgressError(f"host {host!r} resolves to a private or reserved address")
    return host
