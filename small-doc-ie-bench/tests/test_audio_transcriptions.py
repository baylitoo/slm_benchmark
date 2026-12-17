"""Transcription family + the /v1/audio/transcriptions surface."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import wave
from array import array
from pathlib import Path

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

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64
MP3 = b"ID3\x04\x00" + b"\x00" * 64

STT = ModelProfile(
    name="cohere-transcribe-nano",
    model="cohere-transcribe-nano",
    base_url="http://upstream/v1",
    api_key="k",
)


def test_transcription_family_contract() -> None:
    fam = get_family("transcription")
    assert fam.transcription is True
    assert fam.needs_mmproj is True
    assert fam.vision is False
    assert fam.ollama_faithful is False
    assert not chat_capable("transcription", "cohere-transcribe-nano")


def test_cohere_gguf_with_mmproj_resolves_to_transcription() -> None:
    verdict = resolve_family(
        "cohere_asr_v2",
        has_gguf=True,
        has_safetensors=False,
        has_mmproj=True,
        repo_id="ggml-org/cohere-transcribe-2.0-nano-GGUF",
        pipeline_tag="automatic-speech-recognition",
    )
    assert (verdict.verdict, verdict.family) == ("supported", "transcription")
    assert verdict.runtime_note is not None
    assert "34034" in verdict.runtime_note


def test_cohere_gguf_without_mmproj_needs_the_audio_encoder() -> None:
    verdict = resolve_family(
        "cohere_asr_v2", has_gguf=True, has_safetensors=False, has_mmproj=False
    )
    assert (verdict.verdict, verdict.family) == ("needs_family", "transcription")


def test_cohere_safetensors_is_not_sent_to_the_transformers_last_resort() -> None:
    verdict = resolve_family(
        "cohere_asr_v2",
        has_gguf=False,
        has_safetensors=True,
        has_mmproj=False,
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        library_name="transformers",
    )
    assert verdict.verdict == "unsupported"
    assert "GGUF" in verdict.reason


@pytest.fixture
def api(monkeypatch) -> tuple[TestClient, list[httpx.Request]]:
    # These bodies are headers only: pass them through as a node without ffmpeg would.
    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: None)
    def fake_resolver(*, model_profile: str | None = None, **_: object) -> ModelProfile:
        if model_profile == STT.name:
            return STT
        raise ProfileResolutionError(f"model {model_profile!r} is not routable")

    monkeypatch.setattr("docie_bench.chat_api.resolve_extraction_profile", fake_resolver)
    monkeypatch.setattr(
        "docie_bench.chat_api.trigger_deployment_load", lambda _name: _none()
    )

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if b"too-long" in request.content:
            return httpx.Response(
                400,
                json={"error": {"message": "this encoder-decoder model takes a single "
                                "media chunk, the audio may be too long"}},
            )
        return httpx.Response(
            200,
            json={
                "type": "transcript.text.done",
                "text": "Bonjour, la facture est payée.",
                "usage": {"type": "tokens", "input_tokens": 120, "output_tokens": 9},
            },
        )

    configure_http_transport(httpx.MockTransport(handler))
    app = FastAPI()
    app.include_router(chat_router)
    client = TestClient(app)
    yield client, captured
    configure_http_transport(None)


async def _none() -> None:
    return None


def _post(client: TestClient, *, name: str = "memo.wav", body: bytes = WAV, **form: str):
    data = {"model": STT.name, **form}
    return client.post(
        "/v1/audio/transcriptions",
        data=data,
        files={"file": (name, body, "application/octet-stream")},
    )


def test_forwards_audio_and_language_to_the_deployment(api) -> None:
    client, captured = api
    response = _post(client, language="fr")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "text": "Bonjour, la facture est payée.",
        "usage": {"type": "tokens", "input_tokens": 120, "output_tokens": 9},
    }
    sent = captured[-1]
    assert sent.url.path == "/v1/audio/transcriptions"
    assert sent.headers["authorization"] == "Bearer k"
    assert b'name="language"\r\n\r\nfr' in sent.content
    assert b'name="response_format"\r\n\r\njson' in sent.content
    assert b"RIFF" in sent.content


def test_text_format_is_rendered_locally(api) -> None:
    client, captured = api
    response = _post(client, name="memo.mp3", body=MP3, response_format="text")
    assert response.status_code == 200, response.text
    assert response.text == "Bonjour, la facture est payée.\n"
    assert b'name="response_format"\r\n\r\njson' in captured[-1].content


@pytest.mark.parametrize("fmt", ["srt", "vtt", "verbose_json"])
def test_formats_without_timestamps_are_refused(api, fmt: str) -> None:
    client, captured = api
    response = _post(client, response_format=fmt)
    assert response.status_code == 400
    assert not captured


@pytest.mark.parametrize(
    ("name", "body", "status"),
    [
        ("memo.webm", b"\x1aE\xdf\xa3" + b"\x00" * 32, 415),
        ("memo.wav", MP3, 415),
        ("memo.wav", b"", 400),
    ],
)
def test_bad_audio_is_refused_before_the_upstream(api, name: str, body: bytes, status: int) -> None:
    client, captured = api
    response = _post(client, name=name, body=body)
    assert response.status_code == status
    assert response.json()["error"]["type"] == "invalid_audio"
    assert not captured


def test_unknown_model_is_404(api) -> None:
    client, captured = api
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "nope"},
        files={"file": ("memo.wav", WAV, "audio/wav")},
    )
    assert response.status_code == 404
    assert not captured


def test_upstream_refusal_is_surfaced(api) -> None:
    client, _ = api
    response = _post(client, body=WAV + b"too-long")
    assert response.status_code == 400
    assert "too long" in response.json()["error"]["message"]


def test_permission_gate(api, monkeypatch) -> None:
    client, captured = api
    monkeypatch.setattr("docie_bench.chat_api.authz.decide", lambda *_a, **_k: False)
    response = _post(client)
    assert response.status_code == 403
    assert not captured


def test_usage_is_recorded_with_the_transcribe_surface(api, monkeypatch) -> None:
    client, _ = api
    rows: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: rows.append(kw)
    )
    assert _post(client).status_code == 200
    assert rows[-1]["surface"] == "transcribe"
    assert rows[-1]["prompt_tokens"] == 120
    assert rows[-1]["completion_tokens"] == 9


# --- decoding and segmentation ------------------------------------------------

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _tone(seconds: float, *, silence_at: tuple[float, ...] = ()) -> array[int]:
    rate = audio.SAMPLE_RATE
    samples = array("h", (int(8000 * math.sin(i / 8)) for i in range(int(seconds * rate))))
    for at in silence_at:
        start = int(at * rate)
        samples[start : start + rate // 5] = array("h", [0] * (rate // 5))
    return samples


def test_long_audio_is_cut_at_quiet_points_into_short_chunks() -> None:
    samples = _tone(70, silence_at=(24.0, 47.0))

    points = audio.split_points(samples)

    bounds = [0, *points, len(samples)]
    longest = audio.MAX_CHUNK_S * audio.SAMPLE_RATE
    assert all(b - a <= longest for a, b in zip(bounds, bounds[1:], strict=False))
    assert [round(p / audio.SAMPLE_RATE) for p in points] == [24, 47]


def test_without_ffmpeg_browser_formats_are_refused_with_the_accepted_list(api) -> None:
    client, captured = api
    response = _post(client, name="question.webm", body=b"\x1aE\xdf\xa3" + b"\x00" * 32)
    assert response.status_code == 415
    assert ".wav" in response.json()["error"]["message"]
    assert not captured


def _encode(tmp_path: Path, samples: array[int], suffix: str, *codec: str) -> bytes:
    raw = tmp_path / "in.wav"
    raw.write_bytes(audio._wav(samples))
    out = tmp_path / f"out{suffix}"
    argv = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(raw), *codec, str(out)]
    subprocess.run(argv, check=True)  # noqa: S603 - test-built argv
    return out.read_bytes()


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
@pytest.mark.parametrize(
    ("suffix", "codec"),
    [(".webm", ("-c:a", "libopus")), (".ogg", ("-c:a", "libopus")), (".m4a", ("-c:a", "aac"))],
)
def test_browser_recordings_are_decoded_to_16khz_mono_wav(
    api, monkeypatch, tmp_path: Path, suffix: str, codec: tuple[str, ...]
) -> None:
    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: shutil.which("ffmpeg"))
    client, captured = api
    body = _encode(tmp_path, _tone(3), suffix, *codec)

    response = _post(client, name=f"question{suffix}", body=body, language="nl")

    assert response.status_code == 200, response.text
    (sent,) = captured
    wav_at = sent.content.index(b"RIFF")
    with wave.open(io.BytesIO(sent.content[wav_at:]), "rb") as w:
        assert (w.getnchannels(), w.getframerate()) == (1, audio.SAMPLE_RATE)
        assert 2.5 < w.getnframes() / audio.SAMPLE_RATE < 3.5


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_long_audio_is_sent_in_order_and_joined(api, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: shutil.which("ffmpeg"))
    client, captured = api
    body = _encode(tmp_path, _tone(65, silence_at=(25.0, 50.0)), ".ogg", "-c:a", "libopus")

    response = _post(client, name="visit.ogg", body=body)

    assert response.status_code == 200, response.text
    assert len(captured) == 3
    payload = response.json()
    assert payload["text"] == " ".join(["Bonjour, la facture est payée."] * 3)
    assert payload["usage"]["input_tokens"] == 360


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_audio_over_the_limit_is_refused(api, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("docie_bench.audio.ffmpeg", lambda: shutil.which("ffmpeg"))
    monkeypatch.setattr("docie_bench.audio.MAX_AUDIO_S", 2.0)
    client, captured = api
    body = _encode(tmp_path, _tone(3), ".ogg", "-c:a", "libopus")

    response = _post(client, name="visit.ogg", body=body)

    assert response.status_code == 413
    assert not captured


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_decoding_stops_just_past_the_limit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("docie_bench.audio.MAX_AUDIO_S", 2.0)
    body = _encode(tmp_path, _tone(30), ".flac")
    upload = audio.AudioUpload(filename="audio.flac", mime_type="audio/flac", data=body)

    pcm = audio._decode_pcm(upload, shutil.which("ffmpeg") or "ffmpeg")

    assert len(pcm) <= 3.1 * audio.SAMPLE_RATE * 2


def test_usage_records_the_seconds_of_audio(api, monkeypatch) -> None:
    client, _ = api
    rows: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: rows.append(kw)
    )
    two_seconds = audio._wav(array("h", [0] * (2 * audio.SAMPLE_RATE)))

    assert _post(client, body=two_seconds).status_code == 200
    assert rows[-1]["audio_seconds"] == 2.0


def test_an_unknown_length_is_recorded_as_unknown_not_zero(api, monkeypatch) -> None:
    client, _ = api
    rows: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: rows.append(kw)
    )

    assert _post(client, name="memo.mp3", body=MP3).status_code == 200
    assert rows[-1]["audio_seconds"] is None


def test_a_malformed_wav_header_is_an_unknown_length_not_an_error(api, monkeypatch) -> None:
    import struct

    client, _ = api
    rows: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api.usage_store.record_usage", lambda **kw: rows.append(kw)
    )
    body = b"RIFF" + struct.pack("<I", 36) + b"WAVEJUNK" + struct.pack("<I", 0xFFFFFFFF)

    assert _post(client, body=body).status_code == 200
    assert rows[-1]["audio_seconds"] is None
