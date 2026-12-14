"""Egress policy for gateway upstreams (SSRF guard).

The rules live in :mod:`docie_bench.platform.egress`; the gateway applies them
with a stricter host rule: a public host must be a built-in provider or listed
by an operator.

Operator-only configuration (environment, never tenant-editable):

- ``DOCIE_GATEWAY_ALLOWED_HOSTS``: comma-separated public hosts beyond the
  built-in providers; ``*.example.com`` matches subdomains.
- ``DOCIE_GATEWAY_ALLOWED_CIDRS``: comma-separated private ranges a host may
  resolve into (e.g. an in-cluster model server). Suffix an entry with
  ``;http`` to also allow plain HTTP to it. Loopback, link-local (cloud
  metadata) and unspecified addresses stay refused even when listed.

The platform-wide ``DOCIE_EGRESS_ALLOWED_HOSTS`` / ``DOCIE_EGRESS_ALLOWED_CIDRS``
entries are honoured as well.

A URL is resolved once, validated, and the connection is pinned to the
validated address (:class:`PinnedTransport`), so a DNS answer that changes
between the check and the connect cannot redirect the request.
"""

from __future__ import annotations

from docie_bench.platform import egress
from docie_bench.platform.egress import (
    AllowedCidr,
    Destination,
    EgressError,
    IpAddress,
    IpNetwork,
    PinnedTransport,
    always_blocked,
    blocked_address,
    resolve,
)

BUILTIN_HOSTS = frozenset({"api.openai.com", "api.anthropic.com", "api.mistral.ai"})
ALLOWLIST_ENV = "DOCIE_GATEWAY_ALLOWED_HOSTS"
CIDRS_ENV = "DOCIE_GATEWAY_ALLOWED_CIDRS"

POLICY = egress.Policy(
    host_envs=(ALLOWLIST_ENV, egress.HOSTS_ENV),
    cidr_envs=(CIDRS_ENV, egress.CIDRS_ENV),
    builtin_hosts=BUILTIN_HOSTS,
    require_listed=True,
    url_label="upstream base_url",
    host_label="upstream",
)

__all__ = [
    "ALLOWLIST_ENV",
    "BUILTIN_HOSTS",
    "CIDRS_ENV",
    "POLICY",
    "AllowedCidr",
    "Destination",
    "EgressError",
    "IpAddress",
    "IpNetwork",
    "PinnedTransport",
    "allowed_cidrs",
    "allowed_patterns",
    "always_blocked",
    "blocked_address",
    "check_url",
    "host_allowed",
    "resolve",
]


def allowed_patterns() -> list[str]:
    return egress.allowed_patterns(POLICY)


def allowed_cidrs() -> list[AllowedCidr]:
    return egress.allowed_cidrs(POLICY)


def host_allowed(host: str, patterns: list[str] | None = None) -> bool:
    if patterns is None:
        return egress.host_allowed(host, POLICY)
    return host.lower().rstrip(".") in BUILTIN_HOSTS or egress.host_matches(host, patterns)


def check_url(url: str) -> Destination:
    """Resolve and validate ``url``; raise :class:`EgressError` if refused."""
    # This module's ``resolve`` is looked up at call time so tests can replace it.
    return egress.check_url(url, POLICY, resolver=lambda host: resolve(host))
