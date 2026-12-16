"""Audio upload validation for the speech surfaces.

The accepted formats are the ones llama-server's audio decoder reads
(miniaudio in ``mtmd-helper.cpp``: WAV, MP3, FLAC); anything else needs
transcoding first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

AUDIO_MIME_BY_SUFFIX = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}

_MIME_ALIASES = {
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
    if header.startswith(b"ID3") or (
        len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
    ):
        return "audio/mpeg"
    return None


async def read_audio_upload(file: UploadFile, *, max_bytes: int) -> AudioUpload:
    """Read ``file`` up to ``max_bytes`` and check suffix, declared type and content agree."""
    suffix = Path(file.filename or "").suffix.lower()
    expected = AUDIO_MIME_BY_SUFFIX.get(suffix)
    if expected is None:
        allowed = ", ".join(sorted(AUDIO_MIME_BY_SUFFIX))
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
