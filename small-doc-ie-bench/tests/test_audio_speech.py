"""Speech family + the /v1/audio/speech surface (#793)."""

from __future__ import annotations

from array import array

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench import audio
from docie_bench.agents.api import configure_http_transport
from docie_bench.chat_api import router as chat_router
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.workflows.assistant import chat_capable
from docie_bench.serving.arch_registry import resolve_family
from docie_bench.serving.model_store import get_family
from docie_bench.serving.profile_resolver import ProfileResolutionError

TTS = ModelProfile(
    name="lfm3-audio-2b-a1",
    model="lfm3-audio-2b",
    base_url="http://upstream/v1",
    api_key="k",
)
ONE_SECOND = audio._wav(array("h", [0] * audio.SAMPLE_RATE))


def test_speech_family_contract() -> None:
    family = get_family("speech")
    assert family.speech
    assert family.needs_mmproj
    assert not chat_capable("speech", "lfm3-audio-2b")


def test_a_plain_lfm3_with_a_vision_projector_is_not_speech() -> None:
    vl = resolve_family(
        "lfm3",
        has_gguf=True,
        has_safetensors=False,
        has_mmproj=True,
        repo_id="LiquidAI/LFM3-VL-2B-GGUF",
        tags=("image-text-to-text",),
        pipeline_tag="image-text-to-text",
    )
    assert vl.family != "speech"


async def _none() -> None:
    return None


@pytest.fixture
def api(monkeypatch):
    def resolver(*, model_profile: str | None = None, **_: object) -> ModelProfile:
        if model_profile == TTS.name:
            return TTS
        raise ProfileResolutionError(f"model {model_profile!r} is not routable")

    monkeypatch.setattr("docie_bench.chat_api.resolve_extraction_profile", resolver)
    monkeypatch.setattr("docie_bench.chat_api.trigger_deployment_load", lambda _n: _none())
    rows: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: rows.append(kw)
    )
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if b'"voice":"robot"' in request.content:
            return httpx.Response(400, json={"error": {"message": "unknown voice 'robot'"}})
        return httpx.Response(
            200, content=ONE_SECOND, headers={"content-type": "audio/wav;rate=16000"}
        )

    configure_http_transport(httpx.MockTransport(upstream))
    app = FastAPI()
    app.include_router(chat_router)
    yield TestClient(app), sent, rows
    configure_http_transport(None)


def test_forwards_text_voice_and_language_and_returns_the_audio(api) -> None:
    client, sent, rows = api

    response = client.post(
        "/v1/audio/speech",
        json={"model": TTS.name, "input": "Waar is het station?", "voice": "male",
              "language": "nl"},
    )

    assert response.status_code == 200, response.text
    assert response.content == ONE_SECOND
    assert response.headers["content-type"].startswith("audio/wav")
    forwarded = httpx.Response(200, content=sent[0].content).json()
    assert forwarded == {"model": TTS.model, "input": "Waar is het station?",
                         "response_format": "wav", "voice": "male", "lang": "nl"}
    assert rows[-1]["surface"] == "speak"
    assert rows[-1]["audio_seconds"] == 1.0


def test_openai_voice_names_mean_the_default_voice(api) -> None:
    client, sent, _ = api

    client.post("/v1/audio/speech", json={"model": TTS.name, "input": "Bonjour", "voice": "alloy"})

    assert b'"voice"' not in sent[0].content


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"input": "Bonjour"}, 400),
        ({"model": TTS.name, "input": "   "}, 400),
        ({"model": TTS.name, "input": "Bonjour", "response_format": "mp3"}, 400),
        ({"model": TTS.name, "input": "x" * 4097}, 422),
    ],
)
def test_bad_requests_never_reach_the_model(api, body: dict, status: int) -> None:
    client, sent, _ = api
    assert client.post("/v1/audio/speech", json=body).status_code == status
    assert not sent


def test_an_upstream_refusal_is_surfaced(api) -> None:
    client, _, rows = api

    response = client.post(
        "/v1/audio/speech", json={"model": TTS.name, "input": "Hallo", "voice": "robot"}
    )

    assert response.status_code == 400
    assert "unknown voice" in response.json()["error"]["message"]
    assert rows[-1]["status"] == "error"


def test_permission_gate(api, monkeypatch) -> None:
    client, sent, _ = api
    monkeypatch.setattr("docie_bench.chat_api.authz.decide", lambda *_a, **_k: False)
    response = client.post("/v1/audio/speech", json={"model": TTS.name, "input": "Hi"})
    assert response.status_code == 403
    assert not sent
