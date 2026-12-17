"""An audio file parsed as a document: a transcript, one page per segment (#780)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from docie_bench import audio
from docie_bench.agents.api import configure_http_transport
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents import parse_api
from docie_bench.serving.profile_resolver import ProfileResolutionError

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64
STT = ModelProfile(
    name="cohere-transcribe-nano-a1b2c3",
    model="cohere-transcribe-nano",
    base_url="http://upstream/v1",
    api_key="k",
)
HAS_FFMPEG = shutil.which("ffmpeg") is not None


async def _none() -> None:
    return None


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: None)

    def resolver(*, model_profile: str | None = None, **_: object) -> ModelProfile:
        if model_profile == STT.name:
            return STT
        raise ProfileResolutionError(f"model {model_profile!r} is not routable")

    monkeypatch.setattr("docie_bench.chat_api.resolve_extraction_profile", resolver)
    monkeypatch.setattr("docie_bench.chat_api.trigger_deployment_load", lambda _n: _none())
    monkeypatch.setattr(parse_api, "speech_deployments", lambda: [STT.name])
    usage: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: usage.append(kw)
    )
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"text": "Waar is het station?", "usage": {
            "input_tokens": 50, "output_tokens": 6}})

    configure_http_transport(httpx.MockTransport(upstream))
    app = FastAPI()
    app.include_router(parse_api.router)
    yield TestClient(app), sent, usage
    configure_http_transport(None)


def _parse(client: TestClient, name: str, body: bytes, **form: str):
    return client.post(
        "/v1/documents/parse", files={"file": (name, body, "application/octet-stream")}, data=form
    )


def test_an_audio_file_parses_into_a_transcript(api) -> None:
    client, sent, usage = api

    response = _parse(client, "voicemail.wav", WAV, language="nl")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "transcribe"
    assert body["backend_version"] == STT.name
    assert body["text"] == "Waar is het station?"
    (page,) = body["pages"]
    assert page["start_s"] == 0.0
    assert page["blocks"][0]["text"] == "Waar is het station?"
    assert b'name="language"' in sent[0].content
    assert usage[-1]["surface"] == "transcribe"
    assert usage[-1]["tenant_id"]


def test_audio_without_a_speech_model_says_what_to_deploy(api, monkeypatch) -> None:
    client, sent, _ = api
    monkeypatch.setattr(parse_api, "speech_deployments", lambda: [])

    response = _parse(client, "voicemail.wav", WAV)

    assert response.status_code == 409
    assert "cohere-transcribe" in response.json()["detail"]
    assert not sent


def test_audio_with_several_speech_models_asks_which(api, monkeypatch) -> None:
    client, sent, _ = api
    monkeypatch.setattr(parse_api, "speech_deployments", lambda: ["nano-a", "large-b"])

    response = _parse(client, "voicemail.wav", WAV)

    assert response.status_code == 422
    assert "nano-a" in response.json()["detail"]
    assert not sent


def test_audio_is_recognised_by_name_or_declared_type() -> None:
    from starlette.datastructures import Headers, UploadFile

    def upload(name: str, ctype: str) -> UploadFile:
        return UploadFile(file=None, filename=name, headers=Headers({"content-type": ctype}))  # type: ignore[arg-type]

    assert parse_api.is_audio_upload(upload("call.webm", "application/octet-stream"))
    assert parse_api.is_audio_upload(upload("call.mp4", "application/octet-stream"))
    assert parse_api.is_audio_upload(upload("blob", "audio/ogg"))
    assert not parse_api.is_audio_upload(upload("scan.pdf", "application/pdf"))
    assert not parse_api.is_audio_upload(upload("scan.png", "image/png"))


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_a_long_recording_becomes_timed_segments(api, monkeypatch, tmp_path: Path) -> None:
    import math
    from array import array

    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: shutil.which("ffmpeg"))
    client, sent, _ = api
    rate = audio.SAMPLE_RATE
    samples = array("h", (int(8000 * math.sin(i / 8)) for i in range(65 * rate)))
    for at in (25.0, 50.0):
        start = int(at * rate)
        samples[start : start + rate // 5] = array("h", [0] * (rate // 5))
    raw = tmp_path / "in.wav"
    raw.write_bytes(audio._wav(samples))
    out = tmp_path / "visit.ogg"
    argv = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(raw), "-c:a", "libopus",
            str(out)]
    subprocess.run(argv, check=True)  # noqa: S603 - test-built argv

    response = _parse(client, "visit.ogg", out.read_bytes())

    assert response.status_code == 200, response.text
    pages = response.json()["pages"]
    assert len(pages) == 3 == len(sent)
    assert [round(p["start_s"]) for p in pages] == [0, 25, 50]
    assert round(pages[-1]["end_s"]) == 65
    assert pages[1]["markdown"].startswith("**00:25–00:50**")


def test_speech_models_on_other_nodes_are_found(monkeypatch) -> None:
    from docie_bench.serving import profile_resolver

    monkeypatch.setattr(profile_resolver, "_default_live_deployments", lambda: [])
    monkeypatch.setattr(
        profile_resolver,
        "_profiles_on_other_nodes",
        lambda known, yaml: {
            "cohere-transcribe-nano-9f": replace(STT, model="cohere-transcribe-nano"),
            "lfm2.5-350m-1a": replace(STT, model="lfm2.5-350m"),
        },
    )
    monkeypatch.setattr(
        profile_resolver,
        "_store_family",
        lambda key: "transcription" if key == "cohere-transcribe-nano" else None,
    )
    monkeypatch.setattr(profile_resolver, "_catalog_family", lambda key: None)

    assert parse_api.speech_deployments() == ["cohere-transcribe-nano-9f"]
