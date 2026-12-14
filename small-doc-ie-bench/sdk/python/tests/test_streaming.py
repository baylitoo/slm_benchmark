from __future__ import annotations

import asyncio
import base64

import httpx
import pytest
from conftest import BASE, EXTRACTION, KEY, Recorder, sse_body, sse_response

from adbi_platform import AsyncClient, Client, ModelLoadingError, StreamError

FRAMES = [
    {"type": "phase", "phase": "processing"},
    {"type": "delta", "text": '{"invoice_'},
    b": keepalive\n\n",
    {"type": "reset"},
    {"type": "delta", "text": '{"invoice_number": "INV-42"}'},
    {"type": "result", "result": EXTRACTION},
]


def test_extract_stream_decodes_split_frames(mock: Recorder) -> None:
    mock.add("POST", "/v1/extract/stream", sse_response(sse_body(*FRAMES)))
    c = Client(BASE, KEY, transport=httpx.MockTransport(mock))

    events = list(
        c.extract.stream(b"%PDF", filename="claim.pdf", deployment="nuextract3",
                         dynamic_schema_name="claim_form")
    )

    assert [e.type for e in events] == ["phase", "delta", "reset", "delta", "result"]
    assert events[-1].result is not None
    assert events[-1].result.flatten()["invoice_number"] == "INV-42"
    body = Recorder.body(mock.requests[0])
    assert base64.b64decode(body["content_b64"]) == b"%PDF"
    assert body["filename"] == "claim.pdf"
    assert body["dynamic_schema_name"] == "claim_form"
    assert "schema_name" not in body


def test_stream_error_frame_raises(mock: Recorder) -> None:
    error = {"message": "model output truncated", "type": "extraction_error", "code": "502"}
    mock.add(
        "POST",
        "/v1/extract/stream",
        sse_response(sse_body({"type": "phase", "phase": "processing"},
                              {"type": "error", "error": error})),
    )
    c = Client(BASE, KEY, transport=httpx.MockTransport(mock))
    with pytest.raises(StreamError) as info:
        c.extract.stream_result(text="Invoice INV-42", deployment="nuextract3")
    assert info.value.error_type == "extraction_error"
    assert info.value.code == "502"


def test_stream_cold_model_raises_before_streaming(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/extract/stream",
        httpx.Response(202, json={"status": "loading", "deployment": "nuextract3",
                                  "eta_seconds": 45.0, "message": "starting"}),
    )
    c = Client(BASE, KEY, transport=httpx.MockTransport(mock))
    with pytest.raises(ModelLoadingError) as info:
        list(c.extract.stream(text="x", deployment="nuextract3"))
    assert info.value.eta_seconds == 45.0


def test_async_stream_result_and_chat_stream(mock: Recorder) -> None:
    mock.add("POST", "/v1/extract/stream", sse_response(sse_body(*FRAMES), is_async=True))
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "Hel"}}]},
        {"choices": [{"index": 0, "delta": {"content": "lo"}}]},
    ]
    mock.add("POST", "/v1/chat/completions", sse_response(sse_body(*chunks), is_async=True))

    async def go() -> tuple[str, str]:
        async with AsyncClient(BASE, KEY, transport=httpx.MockTransport(mock)) as c:
            result = await c.extract.stream_result(text="Invoice INV-42", deployment="nuextract3")
            stream = await c.chat.completions.create(
                model="lfm2.5-350m", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            text = "".join([chunk.delta_text async for chunk in stream])
            return result.request_id, text

    assert asyncio.run(go()) == ("req_1", "Hello")
    assert Recorder.body(mock.calls("POST", "/v1/chat/completions")[0])["stream"] is True
