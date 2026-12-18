"""Vela decision encoders: detection, trust gate, launch, /v1/systemone."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docie_bench.encoders.server import create_encoder_app
from docie_bench.encoders.vela import RemoteCodeNotTrustedError, VelaBackend
from docie_bench.serving.arch_registry import resolve_family
from docie_bench.serving.catalog import available_backends
from docie_bench.serving.control_plane import ControlPlane, _DefaultSupervisor
from docie_bench.serving.hf_hub import _runtime_for_family
from docie_bench.serving.model_store import ModelStore, get_family
from docie_bench.serving.runtime import EncoderRuntime, RuntimeKind, RuntimeLaunchSpec
from docie_bench.serving.supervisor import PersistentSupervisor

VELA_TAGS = (
    "transformers", "safetensors", "ultrabert", "decision-model", "system-one",
    "vela", "multilingual", "zero-shot-classification", "pii-detection", "custom_code",
)
ANSWER = {
    "model": "vllm-sr/vela3.1-pico-150m",
    "answers": {
        "art9": {
            "type": "choice",
            "choice": "sante",
            "probabilities": {"sante": 0.93, "aucune": 0.07},
        },
        "pii": {
            "type": "span",
            "spans": [
                {"label": "PERSON", "start": 0, "end": 12, "text": "Marie Dubois", "score": 0.99}
            ],
        },
    },
    "usage": {"input_tokens": 41, "output_tokens": 0},
}


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def system_one(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((state, questions))
        if "spans" in questions:
            return {"answers": {"spans": ANSWER["answers"]["pii"]}}
        return ANSWER


def test_vela_repo_resolves_to_its_family_and_names_the_trust_step() -> None:
    verdict = resolve_family(
        "ultrabert", has_gguf=False, has_safetensors=True, has_mmproj=False,
        repo_id="vllm-sr/vela3.1-pico-150m", tags=VELA_TAGS,
        pipeline_tag="zero-shot-classification", architectures=("UltrabertModel",),
    )
    assert (verdict.verdict, verdict.family) == ("supported", "encoder_vela")
    assert "trust_remote_code" in verdict.reason


def test_vela_family_trusts_remote_code_and_answers_decisions() -> None:
    family = get_family("encoder_vela")
    assert (family.analyzer, family.decision, family.trust_remote_code) == (True, True, True)
    assert family.encoder_backend == "vela"
    assert _runtime_for_family("encoder_vela", has_gguf=False) == "encoder"
    assert available_backends("encoder_vela") == ["encoder"]


def test_vela_deploy_launches_with_trust_remote_code(tmp_path: Path) -> None:
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "config.json").write_text("{}")
    (snapshot / "vela3_encoder.py").write_text("")
    root = tmp_path / "models"
    ModelStore(root).add_snapshot(
        name="vela3.1-pico-150m", family="encoder_vela", snapshot_dir=snapshot,
        source="hf:vllm-sr/vela3.1-pico-150m",
    )
    specs: list[RuntimeLaunchSpec] = []

    class Adapter:
        def start(self, spec: RuntimeLaunchSpec, *, log_path: Path | None = None) -> Any:
            from docie_bench.serving.runtime import RuntimeProcess

            specs.append(spec)
            return RuntimeProcess(spec.runtime, f"http://{spec.host}:{spec.port}/v1", 301)

        def is_running(self, pid: int | None) -> bool:
            return pid == 301

        def shutdown(self, pid: int | None, *, timeout: float = 10) -> None:
            pass

        def health(self, spec: RuntimeLaunchSpec, *, timeout: float = 2) -> Any:
            from docie_bench.serving.runtime import HealthResult

            return HealthResult(True, 200)

    supervisor = PersistentSupervisor(
        tmp_path / "state.json", adapters={RuntimeKind.ENCODER: Adapter()}  # type: ignore[dict-item]
    )
    plane = ControlPlane(
        None, None, _DefaultSupervisor(supervisor, planner=None, model_store_root=root), None  # type: ignore[arg-type]
    )
    assert asyncio.run(plane.up("vela3.1-pico-150m", port=8093))["state"] == "ready"
    assert list(specs[-1].extra_args) == ["--backend", "vela", "--trust-remote-code"]


def _spec(*extra: str, env: dict[str, str] | None = None) -> RuntimeLaunchSpec:
    return RuntimeLaunchSpec(
        runtime=RuntimeKind.ENCODER, model="/store/vela/snapshot", alias="vela",
        port=8093, extra_args=extra, env=env or {},
    )


def test_vela_runs_in_its_configured_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCIE_VELA_EXECUTABLE", "/opt/docie-embeddings/bin/docie")
    adapter = EncoderRuntime(
        which=lambda name: name if name.startswith("/opt/") else "/usr/bin/docie"
    )
    vela = adapter.build_command(_spec("--backend", "vela", "--trust-remote-code"))
    assert vela[:2] == ("/opt/docie-embeddings/bin/docie", "encoder")
    assert adapter.probe(_spec("--backend", "vela")).compatible is True
    # Other encoders keep the default interpreter.
    assert adapter.build_command(_spec("--backend", "gliner"))[0] == "/usr/bin/docie"


def test_backend_refuses_to_load_without_trust(tmp_path: Path) -> None:
    (tmp_path / "vela3_encoder.py").write_text("raise SystemExit('must not run')")
    with pytest.raises(RemoteCodeNotTrustedError, match="trust"):
        VelaBackend(str(tmp_path))


def test_backend_maps_spans_for_the_chat_surface() -> None:
    backend = VelaBackend("vela", engine=FakeEngine())
    entities = backend.predict("Marie Dubois a appelé.", ["PERSON"], 0.5)
    assert entities == [
        {"type": "PERSON", "value": "Marie Dubois", "start": 0, "end": 12, "score": 0.99}
    ]


def test_encoder_serves_systemone() -> None:
    engine = FakeEngine()
    app = create_encoder_app(model_id="vela", backend=VelaBackend("vela", engine=engine))
    questions = {
        "art9": {
            "type": "choice",
            "instructions": "Catégorie RGPD art. 9",
            "criteria": {"sante": "santé", "aucune": None},
        }
    }
    with TestClient(app) as client:
        ok = client.post(
            "/v1/systemone",
            json={"state": "Il suit une chimiothérapie.", "questions": questions},
        )
        missing = client.post("/v1/systemone", json={"state": "x"})
    assert ok.status_code == 200
    assert ok.json()["answers"]["art9"]["choice"] == "sante"
    assert engine.calls == [("Il suit une chimiothérapie.", questions)]
    assert missing.status_code == 400


def test_systemone_on_a_non_decision_encoder_is_501() -> None:
    class Ner:
        def predict(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
            return []

    with TestClient(create_encoder_app(model_id="gliner", backend=Ner())) as client:
        response = client.post("/v1/systemone", json={"state": "x", "questions": {"q": {}}})
    assert response.status_code == 501


def test_vela_approval_is_required_even_when_config_is_unreadable() -> None:
    import httpx

    from docie_bench.serving.hf_hub import inspect_repo

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(
                200,
                json={
                    "pipeline_tag": "zero-shot-classification",
                    "tags": list(VELA_TAGS),
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 580_000_000},
                        {"rfilename": "vela3_encoder.py", "size": 40_000},
                        {"rfilename": "config.json", "size": 2_000},
                    ],
                },
            )
        return httpx.Response(503)

    async def run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await inspect_repo("vllm-sr/vela3.1-pico-150m", client=client)

    result = asyncio.run(run())
    assert result["family"] == "encoder_vela"
    assert result["needs_trust_remote_code"] is True
    assert "remote_code_approval_required" in {b["code"] for b in result["blockers"]}


def test_a_repo_missing_its_projector_is_not_unblocked_by_a_family() -> None:
    verdict = resolve_family(
        "qwen2vl", has_gguf=True, has_safetensors=False, has_mmproj=False,
        repo_id="owner/Qwen2-VL-2B-GGUF",
    )
    assert verdict.verdict == "needs_family"
    assert verdict.missing_artifact is True
