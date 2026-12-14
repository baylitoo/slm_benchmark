"""deploy/lib/envgen.py: the .env generator install.sh runs on the target host."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
NODE_EXAMPLE = (REPO_ROOT / ".env.serving-node.example").read_text(encoding="utf-8")


def _load_envgen() -> Any:
    spec = importlib.util.spec_from_file_location(
        "adbi_deploy_envgen", REPO_ROOT / "deploy" / "lib" / "envgen.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


envgen = _load_envgen()


def _counter() -> Callable[[], str]:
    count = iter(range(1, 1000))
    return lambda: f"{next(count):064x}"


def test_central_generates_every_secret_once_and_declares_every_example_key() -> None:
    first = envgen.build_plan("central", ENV_EXAMPLE, secret_factory=_counter())
    values = envgen.parse_env(first.text)

    assert first.ok
    assert sorted(first.generated) == sorted([*envgen.CENTRAL_SECRETS, "API_KEYS"])
    assert all(len(values[k]) == 64 for k in envgen.CENTRAL_SECRETS)
    assert envgen.missing_keys(first.text, ENV_EXAMPLE) == []
    # Never sourced: the literal reference in DATABASE_URL survives.
    assert values["DATABASE_URL"] == "postgresql+psycopg://docie:${POSTGRES_PASSWORD}@postgres:5432/docie"

    second = envgen.build_plan(
        "central", ENV_EXAMPLE, first.text, secret_factory=lambda: pytest.fail("regenerated")
    )
    assert second.text == first.text
    assert second.generated == []
    assert second.operator_key == ""
    assert sorted(second.kept) == sorted([*envgen.CENTRAL_SECRETS, "API_KEYS"])


def test_central_is_secure_by_default_and_the_operator_key_is_never_rotated() -> None:
    first = envgen.build_plan("central", ENV_EXAMPLE, secret_factory=_counter())
    values = envgen.parse_env(first.text)

    assert values["AUTH_REQUIRED"] == "true"
    assert values["API_KEYS"] == f"{first.operator_key}:operator"
    assert envgen.mask("API_KEYS", values["API_KEYS"]).count(first.operator_key) == 0

    rerun = envgen.build_plan("central", ENV_EXAMPLE, first.text, secret_factory=_counter())
    assert envgen.parse_env(rerun.text)["API_KEYS"] == values["API_KEYS"]
    assert rerun.operator_key == ""


def test_insecure_dev_keeps_auth_off_without_an_operator_key() -> None:
    plan = envgen.build_plan(
        "central", ENV_EXAMPLE, secret_factory=_counter(), insecure_dev=True
    )
    values = envgen.parse_env(plan.text)

    assert values["AUTH_REQUIRED"] == "false"
    assert values["API_KEYS"] == ""
    assert plan.operator_key == ""


def test_existing_values_and_comments_are_preserved_and_missing_keys_appended() -> None:
    existing = "# operator note\nPOSTGRES_PASSWORD=keepme\nAPI_PORT=9000\nCUSTOM_FLAG=1\n"
    plan = envgen.build_plan(
        "central",
        ENV_EXAMPLE,
        existing,
        overrides={"POSTGRES_BIND_HOST": "10.8.0.1"},
        secret_factory=_counter(),
    )
    values = envgen.parse_env(plan.text)

    assert plan.text.startswith("# operator note\nPOSTGRES_PASSWORD=keepme\nAPI_PORT=9000\n")
    assert values["POSTGRES_PASSWORD"] == "keepme"  # noqa: S105
    assert values["API_PORT"] == "9000"
    assert values["CUSTOM_FLAG"] == "1"
    assert values["POSTGRES_BIND_HOST"] == "10.8.0.1"
    assert "POSTGRES_PASSWORD" not in plan.generated
    assert envgen.missing_keys(plan.text, ENV_EXAMPLE) == []


def test_node_inherits_shared_secrets_from_central_and_never_generates_them() -> None:
    central = envgen.build_plan("central", ENV_EXAMPLE, secret_factory=_counter()).text
    node_settings = {
        "DOCIE_DB_HOST": "10.8.0.1",
        "DOCIE_SERVING_ADVERTISE_HOST": "10.8.0.7",
        "DOCIE_SERVING_PUBLISH_IP": "10.8.0.7",
        "DOCIE_SERVING_NODE_ID": "rocky-llm",
    }
    plan = envgen.build_plan(
        "node",
        ENV_EXAMPLE,
        node_example_text=NODE_EXAMPLE,
        central_env_text=central,
        overrides=node_settings,
        secret_factory=lambda: pytest.fail("a node generated a secret"),
    )
    node, shared = envgen.parse_env(plan.text), envgen.parse_env(central)

    assert plan.ok, plan.missing_required
    for key in (*envgen.SHARED_SECRETS, "AUTH_REQUIRED", "API_KEYS"):
        assert node[key] == shared[key]
    # The node delta replaces the central's per-node values on a fresh copy.
    assert node["DOCIE_SERVING_PORT_RANGE_END"] == "8107"
    assert envgen.missing_keys(plan.text, ENV_EXAMPLE) == []
    assert envgen.missing_keys(plan.text, NODE_EXAMPLE) == []


def test_node_without_central_secrets_is_refused(tmp_path: Path) -> None:
    example = tmp_path / ".env.example"
    example.write_text(ENV_EXAMPLE, encoding="utf-8")
    target = tmp_path / ".env"

    code = envgen.main(
        ["--role", "node", "--example", str(example), "--env", str(target),
         "--set", "DOCIE_DB_HOST=10.8.0.1"]
    )

    assert code == 3
    assert not target.exists()


def test_missing_answers_file_is_refused(tmp_path: Path) -> None:
    example = tmp_path / ".env.example"
    example.write_text(ENV_EXAMPLE, encoding="utf-8")
    target = tmp_path / ".env"

    code = envgen.main(
        ["--role", "central", "--example", str(example), "--env", str(target),
         "--answers", str(tmp_path / "answrs.env")]
    )

    assert code == 2
    assert not target.exists()


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
def test_node_rerun_keeps_its_node_id_and_memory_limit(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DOCIE_SERVING_NODE_ID=rocky-llm\nDOCIE_SERVING_MEM_LIMIT=12g\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "envgen-args"
    shim = bin_dir / "python3"
    shim.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{args_file.as_posix()}"\n')
    shim.chmod(0o755)
    path = os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")])

    subprocess.run(  # noqa: S603
        ["sh", "deploy/install.sh", "--role", "node", "--yes", "--skip-checks", "--dry-run",  # noqa: S607
         "--env-file", env_file.as_posix(), "--central-ip", "127.0.0.1",
         "--node-ip", "10.8.0.2"],
        cwd=REPO_ROOT, env={**os.environ, "PATH": path}, capture_output=True, timeout=60,
    )

    args = args_file.read_text().splitlines()
    assert "DOCIE_SERVING_NODE_ID=rocky-llm" in args
    assert "DOCIE_SERVING_MEM_LIMIT=12g" in args
