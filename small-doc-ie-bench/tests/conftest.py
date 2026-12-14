from __future__ import annotations

import os

import pytest

# Tests must be hermetic: a developer's local .env (model profiles, compose
# ports, auth) must never change test results. docie_bench.settings reads this
# flag at import time, so it has to be set here — conftest runs before any test
# module imports the package. Shell-exported variables still apply (see below).
os.environ["DOCIE_IGNORE_ENV_FILE"] = "1"

# The API now fails closed by default (AUTH_REQUIRED=true, B3). The existing
# suite exercises /v1 routes via TestClient without sending keys, so default the
# test session to auth-off; tests that assert auth behaviour opt back in by
# monkeypatching docie_bench.security.get_quota_manager. os.environ takes
# precedence over any .env, so this wins regardless of a local .env file.
os.environ.setdefault("AUTH_REQUIRED", "false")
os.environ.setdefault("API_KEYS", "")

# ModelCatalog lazily runs init_engine() (so CLI entrypoints work without an
# explicit init), which reads DATABASE_URL from settings. Force it empty so a
# developer's local .env pointing at the live compose Postgres can never be
# picked up mid-test: tests that need a database init one explicitly (sqlite).
os.environ.setdefault("DATABASE_URL", "")


@pytest.fixture(autouse=True)
def _reset_quota_cache():
    """Isolate per-process rate-limit/concurrency state between tests."""
    from docie_bench import security

    def _clear() -> None:
        cache_clear = getattr(security.get_quota_manager, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The egress guard never resolves for real in tests: a hostname is one
    public address, a literal IP is itself."""
    import ipaddress

    from docie_bench.platform import egress

    def resolve(host: str) -> list[egress.IpAddress]:
        try:
            return [ipaddress.ip_address(host)]
        except ValueError:
            return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(egress, "resolve", resolve)
