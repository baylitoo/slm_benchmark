#!/usr/bin/env python3
"""Generate or complete a stack `.env` for the central or a serving-node role.

Runs on the target host with the system python3, so it is stdlib-only.

Guarantees:
- a secret is generated only when its value is empty; an existing value is
  never replaced, so re-running is safe;
- the file is parsed line by line and never shell-sourced, so literal
  `${POSTGRES_PASSWORD}` references and comments survive untouched;
- a serving node never generates the secrets it shares with the central stack
  (Postgres password, Inngest keys): they must come from the central `.env`.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field

ROLES = ("central", "node")

# Hex keeps every value URI-safe (POSTGRES_PASSWORD is interpolated into
# postgres:// URLs) and satisfies Inngest's even-length-hex key format.
SHARED_SECRETS = ("POSTGRES_PASSWORD", "INNGEST_EVENT_KEY", "INNGEST_SIGNING_KEY")
CENTRAL_SECRETS = SHARED_SECRETS + ("API_KEY_ENCRYPTION_KEY", "STUDIO_SESSION_SECRET")
NODE_REQUIRED = (
    "DOCIE_DB_HOST",
    "DOCIE_SERVING_ADVERTISE_HOST",
    "DOCIE_SERVING_PUBLISH_IP",
)
REQUIRED = {
    "central": CENTRAL_SECRETS,
    "node": SHARED_SECRETS + NODE_REQUIRED,
}
SECRET_KEYS = frozenset(CENTRAL_SECRETS) | {"API_KEYS", "JUDGE0_AUTH_TOKEN"}
# API_KEYS entry for the generated operator key: "<key>:<tenant>" (security.parse_api_keys).
OPERATOR_TENANT = "operator"

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
APPENDED_HEADER = "# --- added by deploy/install.sh ---"


def _unquote(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def parse_env(text: str) -> dict[str, str]:
    """Uncommented KEY=VALUE pairs; the first occurrence of a key wins."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = _ASSIGNMENT.match(line)
        if match and match.group(1) not in values:
            values[match.group(1)] = _unquote(match.group(2))
    return values


def missing_keys(env_text: str, example_text: str) -> list[str]:
    """Keys the example declares (uncommented) that the env file lacks."""
    present = parse_env(env_text)
    return [key for key in parse_env(example_text) if key not in present]


def new_secret() -> str:
    return secrets.token_hex(32)


def mask(key: str, value: str) -> str:
    if key in SECRET_KEYS and value:
        return f"{value[:4]}...({len(value)} chars)"
    return value


def apply_updates(text: str, updates: dict[str, str]) -> str:
    """Rewrite the first assignment of each key in place; append the rest."""
    remaining = dict(updates)
    out: list[str] = []
    for line in text.splitlines():
        match = _ASSIGNMENT.match(line)
        if match and match.group(1) in remaining:
            key = match.group(1)
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    if remaining:
        if APPENDED_HEADER not in out:
            if out and out[-1].strip():
                out.append("")
            out.append(APPENDED_HEADER)
        out.extend(f"{key}={value}" for key, value in remaining.items())
    return "\n".join(out) + "\n"


@dataclass
class Plan:
    role: str
    text: str
    generated: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    operator_key: str = ""

    @property
    def ok(self) -> bool:
        return not self.missing_required and not self.errors


def build_plan(
    role: str,
    example_text: str,
    existing_text: str | None = None,
    *,
    node_example_text: str | None = None,
    central_env_text: str | None = None,
    overrides: dict[str, str] | None = None,
    secret_factory: Callable[[], str] = new_secret,
    insecure_dev: bool = False,
) -> Plan:
    """Compute the new `.env` content without touching the filesystem.

    central: start from the existing file (or the example), add any key the
    example declares that is missing, fill empty secrets.

    node: start from the existing node file, or from a copy of the central
    `.env` (or the example). The node delta (`.env.serving-node.example`) is
    applied over a fresh copy -- its port window and endpoints are per-node --
    but only fills gaps in an existing node file.

    central is secure by default: AUTH_REQUIRED=true and an operator key in
    API_KEYS, generated only when API_KEYS is empty. `insecure_dev` turns auth
    off for a local trial instead. A node inherits both from the central.
    """
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    overrides = dict(overrides or {})
    fresh = existing_text is None
    if fresh:
        base = central_env_text if (role == "node" and central_env_text) else example_text
    else:
        base = existing_text or ""
    current = parse_env(base)
    plan = Plan(role=role, text=base)
    updates: dict[str, str] = {}

    for key, value in parse_env(example_text).items():
        if key not in current:
            updates[key] = value
            plan.added.append(key)

    if role == "node" and node_example_text:
        for key, value in parse_env(node_example_text).items():
            if key not in current:
                if key not in updates:
                    plan.added.append(key)
                updates[key] = value
            elif fresh and current[key] != value:
                updates[key] = value
                plan.changed.append(key)

    for key, value in overrides.items():
        merged = updates.get(key, current.get(key))
        if merged == value:
            continue
        if key in current or key in updates:
            if key not in plan.added and key not in plan.changed:
                plan.changed.append(key)
        else:
            plan.added.append(key)
        updates[key] = value

    if role == "central":
        auth = "false" if insecure_dev else "true"
        if updates.get("AUTH_REQUIRED", current.get("AUTH_REQUIRED")) != auth:
            if "AUTH_REQUIRED" not in plan.changed and "AUTH_REQUIRED" not in plan.added:
                plan.changed.append("AUTH_REQUIRED")
            updates["AUTH_REQUIRED"] = auth
        if not insecure_dev:
            if not updates.get("API_KEYS", current.get("API_KEYS", "")):
                plan.operator_key = secret_factory()
                updates["API_KEYS"] = f"{plan.operator_key}:{OPERATOR_TENANT}"
                plan.generated.append("API_KEYS")
                for bucket in (plan.added, plan.changed):
                    if "API_KEYS" in bucket:
                        bucket.remove("API_KEYS")
            elif "API_KEYS" not in updates:
                plan.kept.append("API_KEYS")
        for key in CENTRAL_SECRETS:
            if not updates.get(key, current.get(key, "")):
                updates[key] = secret_factory()
                plan.generated.append(key)
                if key in plan.added:
                    plan.added.remove(key)
                if key in plan.changed:
                    plan.changed.remove(key)
            elif key in current and key not in updates:
                plan.kept.append(key)
    else:
        plan.kept.extend(k for k in SHARED_SECRETS if current.get(k) and k not in updates)

    plan.text = apply_updates(base, updates) if updates else base
    final = parse_env(plan.text)
    plan.missing_required = [k for k in REQUIRED[role] if not final.get(k)]
    if role == "node" and central_env_text:
        central_id = parse_env(central_env_text).get("DOCIE_SERVING_NODE_ID")
        if central_id and final.get("DOCIE_SERVING_NODE_ID") == central_id:
            plan.errors.append(
                f"DOCIE_SERVING_NODE_ID={central_id} is the central's id; every node needs its own"
            )
    return plan


def write_atomic(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".env.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read(path: str | None) -> str | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _parse_sets(pairs: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            raise SystemExit(f"envgen: --set expects KEY=VALUE, got {pair!r}")
        result[key] = value
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--example", required=True, help="path to .env.example")
    parser.add_argument("--env", required=True, help="the .env to create or complete")
    parser.add_argument("--node-example", help="path to .env.serving-node.example")
    parser.add_argument("--from-central", help="node: a copy of the central .env")
    parser.add_argument("--answers", help="file of KEY=VALUE lines to apply")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--insecure-dev",
        action="store_true",
        help="central: AUTH_REQUIRED=false and no operator key (local trials only)",
    )
    parser.add_argument(
        "--key-out",
        help="write a newly generated operator key here (mode 600) instead of printing it",
    )
    args = parser.parse_args(argv)

    example = _read(args.example)
    if example is None:
        print(f"envgen: {args.example} not found", file=sys.stderr)
        return 2
    answers = _read(args.answers)
    if args.answers and answers is None:
        print(f"envgen: {args.answers} not found", file=sys.stderr)
        return 2
    overrides = parse_env(answers or "")
    overrides.update(_parse_sets(args.set))
    central = _read(args.from_central)
    if args.from_central and central is None:
        print(f"envgen: {args.from_central} not found", file=sys.stderr)
        return 2

    plan = build_plan(
        args.role,
        example,
        _read(args.env),
        node_example_text=_read(args.node_example),
        central_env_text=central,
        overrides=overrides,
        insecure_dev=args.insecure_dev,
    )
    final = parse_env(plan.text)
    for label, keys in (
        ("generated", plan.generated),
        ("set", plan.changed),
        ("added", plan.added),
        ("kept", plan.kept),
    ):
        for key in keys:
            print(f"{label:<9} {key}={mask(key, final.get(key, ''))}")
    for error in plan.errors:
        print(f"envgen: {error}", file=sys.stderr)
    if plan.missing_required:
        print(
            "envgen: required values are empty: {}".format(", ".join(plan.missing_required)),
            file=sys.stderr,
        )
    if not plan.ok:
        if args.role == "node" and plan.missing_required:
            print(
                "envgen: a node takes POSTGRES_PASSWORD and the Inngest keys from the "
                "central .env (--from-central); it never generates them.",
                file=sys.stderr,
            )
        return 3
    if args.dry_run:
        print(f"envgen: dry run, {args.env} not written")
        return 0
    if _read(args.env) == plan.text:
        print(f"envgen: {args.env} already complete, unchanged")
        return 0
    write_atomic(args.env, plan.text)
    print(f"envgen: wrote {args.env} (mode 600)")
    if plan.operator_key:
        if args.key_out:
            write_atomic(args.key_out, plan.operator_key + "\n")
        else:
            print(f"OPERATOR API KEY (shown once, store it now): {plan.operator_key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
