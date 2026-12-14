"""deploy/bundle/verify_bundle.py and the static packaging files around it."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY = REPO_ROOT / "deploy"


def _load_verify() -> Any:
    spec = importlib.util.spec_from_file_location(
        "adbi_deploy_verify_bundle", DEPLOY / "bundle" / "verify_bundle.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vb = _load_verify()


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    weights = tmp_path / "src" / "lfm2.5-350m-Q4_K_M.gguf"
    weights.parent.mkdir()
    weights.write_bytes(b"GGUF" + b"\x00" * 2048)
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "models": [{
            "name": "lfm2.5-350m",
            "family": "openai_chat",
            "file": "models/lfm2.5-350m-Q4_K_M.gguf",
            "source": str(weights),
        }],
    }), encoding="utf-8")
    root = tmp_path / "bundle"
    (root / "images").mkdir(parents=True)
    (root / "images" / "redis_7-alpine.tar").write_bytes(b"layer" * 100)
    (root / "images" / "images.tsv").write_text(
        "redis:7-alpine\tsha256:abc\timages/redis_7-alpine.tar\n", encoding="utf-8"
    )
    (root / "repo").mkdir()
    (root / "repo" / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    assert vb.stage_models(str(manifest), str(root)) == 1
    vb.seal(str(root))
    return root


def test_a_sealed_bundle_verifies_and_records_model_hashes(bundle: Path) -> None:
    assert vb.verify(str(bundle)) == []
    models = json.loads((bundle / "models.manifest.json").read_text(encoding="utf-8"))
    entry = models["models"][0]
    assert "source" not in entry
    assert entry["sha256"] == vb.sha256_file(str(bundle / entry["file"]))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["images"] == [
        {"ref": "redis:7-alpine", "id": "sha256:abc", "file": "images/redis_7-alpine.tar"}
    ]


def test_corrupted_missing_and_extra_files_are_all_reported(bundle: Path) -> None:
    weights = bundle / "models" / "lfm2.5-350m-Q4_K_M.gguf"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0xFF
    weights.write_bytes(bytes(data))
    (bundle / "repo" / "docker-compose.yml").unlink()
    (bundle / "models" / "stray.gguf").write_bytes(b"x")

    problems = vb.verify(str(bundle))

    assert "sha256 mismatch: models/lfm2.5-350m-Q4_K_M.gguf" in problems
    assert "missing: repo/docker-compose.yml" in problems
    assert "not in manifest: models/stray.gguf" in problems
    assert vb.main(["verify", str(bundle)]) == 1


def test_manifest_paths_cannot_escape_the_bundle(bundle: Path) -> None:
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"].append({"path": "../etc/passwd", "sha256": "0" * 64, "size_bytes": 1})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "unsafe path in manifest: '../etc/passwd'" in vb.verify(str(bundle))
    assert vb.validate_models_manifest(
        {
            "schema_version": 1,
            "models": [{"name": "a", "family": "openai_chat", "file": "/abs.gguf"}],
        }
    ) == ["models[0].file must be a relative path under models/"]


def test_example_models_manifest_matches_the_schema_rules() -> None:
    bundle_dir = DEPLOY / "bundle"
    example = json.loads((bundle_dir / "models.manifest.example.json").read_text(encoding="utf-8"))
    schema = json.loads((bundle_dir / "models.manifest.schema.json").read_text(encoding="utf-8"))

    assert vb.validate_models_manifest(example) == []
    allowed = set(schema["properties"]["models"]["items"]["properties"])
    assert all(set(model) <= allowed for model in example["models"])


def test_override_templates_only_touch_services_the_base_files_define() -> None:
    central = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    node_file = REPO_ROOT / "docker-compose.serving-node.yml"
    node = yaml.safe_load(node_file.read_text(encoding="utf-8"))
    for template, base in (("central.override.yml", central), ("node.override.yml", node)):
        override = yaml.safe_load((DEPLOY / "templates" / template).read_text(encoding="utf-8"))
        assert set(override["services"]) <= set(base["services"]), template
        # `ports` lists append on merge; bindings stay env-driven.
        assert all("ports" not in svc for svc in override["services"].values()), template


@pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX sh")
@pytest.mark.parametrize(
    "script", ["install.sh", "bundle/build_bundle.sh", "bundle/load_bundle.sh"]
)
def test_shell_scripts_parse(script: str) -> None:
    path = DEPLOY / script
    assert b"\r\n" not in path.read_bytes()
    subprocess.run(["sh", "-n", str(path)], check=True)  # noqa: S603, S607
