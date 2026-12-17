"""Audio uploads for the speech surfaces: validation, decoding, segmentation.

llama-server decodes WAV, MP3 and FLAC only (miniaudio in ``mtmd-helper.cpp``)
and refuses audio past ~30 s for encoder-decoder models. With ffmpeg on the
PATH, every upload is decoded to 16 kHz mono and split at quiet points into
WAV chunks of at most ``MAX_CHUNK_S``, so browser recordings (WebM/Opus,
Ogg, MP4/AAC) and long audio work. Without ffmpeg, the three native formats
pass through unchanged and the others are refused.
"""

from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
import tempfile
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

NATIVE_MIME_BY_SUFFIX = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}
DECODED_MIME_BY_SUFFIX = {
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
}
AUDIO_MIME_BY_SUFFIX = {**NATIVE_MIME_BY_SUFFIX, **DECODED_MIME_BY_SUFFIX}

SAMPLE_RATE = 16_000
MAX_CHUNK_S = 28.0
MIN_CHUNK_S = 20.0
MAX_AUDIO_S = 600.0
DECODE_TIMEOUT_S = 60.0
_WINDOW = SAMPLE_RATE // 10

_MIME_ALIASES = {
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/aac": "audio/mp4",
    "video/mp4": "audio/mp4",
    "video/webm": "audio/webm",
    "audio/opus": "audio/ogg",
    "audio/mp3": "audio/mpeg",
    "audio/vnd.wave": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/x-wav": "audio/wav",
}

_GENERIC_MIME_TYPES = {"", "application/octet-stream", "binary/octet-stream"}


class AudioUploadError(ValueError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class AudioUpload:
    filename: str
    mime_type: str
    data: bytes


def detect_audio_mime_type(header: bytes) -> str | None:
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio/wav"
    if header.startswith(b"fLaC"):
        return "audio/flac"
    if header.startswith(b"\x1aE\xdf\xa3"):
        return "audio/webm"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    if header[4:8] == b"ftyp":
        return "audio/mp4"
    if header.startswith(b"ID3") or (
        len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
    ):
        return "audio/mpeg"
    return None


async def read_audio_upload(file: UploadFile, *, max_bytes: int) -> AudioUpload:
    """Read ``file`` up to ``max_bytes`` and check suffix, declared type and content agree."""
    suffix = Path(file.filename or "").suffix.lower()
    expected = AUDIO_MIME_BY_SUFFIX.get(suffix)
    if expected is not None and expected not in NATIVE_MIME_BY_SUFFIX.values() and not ffmpeg():
        expected = None
    if expected is None:
        accepted = AUDIO_MIME_BY_SUFFIX if ffmpeg() else NATIVE_MIME_BY_SUFFIX
        allowed = ", ".join(sorted(accepted))
        raise AudioUploadError(
            f"unsupported audio file {suffix or '(no suffix)'!r}; accepted: {allowed}",
            status_code=415,
        )
    claimed = (file.content_type or "").lower().partition(";")[0].strip()
    claimed = _MIME_ALIASES.get(claimed, claimed)
    if claimed not in _GENERIC_MIME_TYPES and claimed != expected:
        raise AudioUploadError(
            "declared content type does not match the audio suffix", status_code=415
        )
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise AudioUploadError(f"audio file too large, max {max_bytes} bytes", status_code=413)
    if not data:
        raise AudioUploadError("audio file is empty", status_code=400)
    detected = detect_audio_mime_type(data[:64])
    if detected != expected:
        raise AudioUploadError(
            f"audio content does not match its suffix; detected {detected or 'unknown'}",
            status_code=415,
        )
    return AudioUpload(filename=f"audio{suffix}", mime_type=expected, data=data)


@dataclass(frozen=True)
class AudioChunk:
    filename: str
    mime_type: str
    data: bytes
    #: Where the chunk sits in the original audio; ``end_s`` is None when the
    #: audio was passed through undecoded (no ffmpeg), so its length is unknown.
    start_s: float = 0.0
    end_s: float | None = None


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _decode_pcm(upload: AudioUpload, binary: str) -> bytes:
    suffix = Path(upload.filename).suffix
    # A file, not a pipe: MP4 needs a seekable input when its index is at the end.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as source:
        source.write(upload.data)
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv; the input is our own temp file
            # -t bounds the decoded output: a small, highly compressed file
            # (minutes of silence) cannot expand past the limit in memory.
            [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", source.name,
             "-t", str(MAX_AUDIO_S + 1), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-f", "s16le", "pipe:1"],
            capture_output=True,
            timeout=DECODE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioUploadError("audio took too long to decode", status_code=413) from exc
    finally:
        Path(source.name).unlink(missing_ok=True)
    if done.returncode != 0 or not done.stdout:
        reason = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no audio"]
        raise AudioUploadError(f"could not decode the audio: {reason[0]}", status_code=415)
    return done.stdout


def split_points(samples: array[int], *, rate: int = SAMPLE_RATE) -> list[int]:
    """Chunk boundaries (sample indexes): each chunk at most ``MAX_CHUNK_S``,
    cut at the quietest 100 ms window after ``MIN_CHUNK_S``."""
    longest, shortest = int(MAX_CHUNK_S * rate), int(MIN_CHUNK_S * rate)
    window = rate // 10
    points, start = [], 0
    while len(samples) - start > longest:
        best, best_energy = start + longest, None
        for at in range(start + shortest, start + longest - window + 1, window):
            energy = sum(abs(v) for v in samples[at : at + window])
            if best_energy is None or energy < best_energy:
                best, best_energy = at + window // 2, energy
        points.append(best)
        start = best
    return points


def _wav(samples: array[int]) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    return out.getvalue()


def _prepare(upload: AudioUpload) -> list[AudioChunk]:
    binary = ffmpeg()
    if binary is None:
        return [
            AudioChunk(
                upload.filename, upload.mime_type, upload.data, 0.0, _wav_seconds(upload.data)
            )
        ]
    samples = array("h")
    samples.frombytes(_decode_pcm(upload, binary))
    if len(samples) > MAX_AUDIO_S * SAMPLE_RATE:
        raise AudioUploadError(
            f"audio longer than {int(MAX_AUDIO_S)} s; split it before sending", status_code=413
        )
    bounds = [0, *split_points(samples), len(samples)]
    return [
        AudioChunk(
            f"audio-{i}.wav", "audio/wav", _wav(samples[a:b]), a / SAMPLE_RATE, b / SAMPLE_RATE
        )
        for i, (a, b) in enumerate(zip(bounds, bounds[1:], strict=False))
        if b > a
    ]


def _wav_seconds(data: bytes) -> float | None:
    """Length of a WAV from its header; None for anything else or a bad header."""
    if not data.startswith(b"RIFF"):
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate = w.getframerate()
            return w.getnframes() / rate if rate else None
    except Exception:  # noqa: BLE001 - usage metadata must never fail the request
        return None


def audio_length(chunks: list[AudioChunk]) -> float | None:
    """Total seconds of audio across ``chunks``; None when any length is unknown."""
    if any(chunk.end_s is None for chunk in chunks):
        return None
    return round(sum((chunk.end_s or 0.0) - chunk.start_s for chunk in chunks), 2)


async def prepare_audio(upload: AudioUpload) -> list[AudioChunk]:
    """What to send upstream, in order: decoded 16 kHz mono WAV chunks, or
    the upload unchanged when ffmpeg is not installed."""
    return await asyncio.to_thread(_prepare, upload)
