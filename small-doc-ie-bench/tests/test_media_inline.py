from __future__ import annotations

import asyncio
import base64
import ipaddress
from typing import Any

import httpx
import pytest

from docie_bench.platform import egress, media_inline
from docie_bench.serving.runtime import RuntimeConfigurationError, RuntimeKind, RuntimeLaunchSpec

PNG = b"\x89PNG\r\n\x1a\nfake"


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """img.example resolves public, internal.example private; every GET is logged."""
    seen: list[str] = []

    def resolve(host: str) -> list[egress.IpAddress]:
        address = "10.0.0.5" if host.startswith("internal") else "93.184.216.34"
        return [ipaddress.ip_address(address)]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.headers['host']}{request.url.path}")
        if request.url.path.endswith(".html"):
            return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})
        return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})

    monkeypatch.setattr(egress, "resolve", resolve)
    egress.configure_http_transports(httpx.MockTransport(handler), httpx.MockTransport(handler))
    yield seen
    egress.configure_http_transports(None, None)


def _message(url: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this"},
                {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            ],
        }
    ]


def test_a_public_image_becomes_a_data_uri(served):
    out = asyncio.run(media_inline.inline_remote_media(_message("https://img.example/a.png")))
    part = out[0]["content"][1]
    assert part["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert part["image_url"]["detail"] == "high"
    assert out[0]["content"][0] == {"type": "text", "text": "Read this"}
    assert served == ["img.example/a.png"]


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://internal.example/a.png", "private"),
        ("http://img.example/a.png", "https"),
        ("https://img.example/page.html", "did not return image"),
    ],
)
def test_refused_media_is_an_error_and_never_forwarded(served, url, reason):
    with pytest.raises(media_inline.MediaFetchError, match=reason):
        asyncio.run(media_inline.inline_remote_media(_message(url)))


def test_messages_without_remote_media_are_untouched(served):
    malformed = {"role": "user", "content": [{"type": []}, {"type": {}}]}
    plain = {"role": "user", "content": "hi"}
    messages = [*_message("data:image/png;base64,AAAA"), plain, malformed]
    assert asyncio.run(media_inline.inline_remote_media(messages)) is messages
    assert served == []


def test_only_runtimes_that_fetch_on_their_own_are_inlined():
    assert media_inline.needs_inlining("vllm")
    assert not media_inline.needs_inlining("llamacpp")
    assert not media_inline.needs_inlining(None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"extra_args": ("--media-allow-private-urls",)},
        {"extra_args": ("--media-path=/data",)},
        {"env": {"LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS": "1"}},
    ],
)
def test_a_deployment_cannot_let_llama_server_fetch_private_media(overrides):
    with pytest.raises(RuntimeConfigurationError, match="#764"):
        RuntimeLaunchSpec(runtime=RuntimeKind.LLAMACPP, model="m.gguf", alias="m", **overrides)


def test_too_many_remote_parts_are_refused_before_any_fetch(served):
    urls = [f"https://img.example/{i}.png" for i in range(9)]
    parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    with pytest.raises(media_inline.MediaFetchError, match="at most 8"):
        asyncio.run(media_inline.inline_remote_media([{"role": "user", "content": parts}]))
    assert served == []


def test_engine_labels_map_to_profile_runtimes():
    from docie_bench.serving.placement_resolver import runtime_of_engine

    assert runtime_of_engine("vllm") == "vllm"
    assert runtime_of_engine("llama-server") == "llamacpp"
    assert runtime_of_engine("") is None


def test_the_chat_route_inlines_media_for_a_vllm_deployment(served, monkeypatch):
    import json

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from docie_bench.agents.api import configure_http_transport
    from docie_bench.chat_api import router
    from docie_bench.llm.model_profiles import ModelProfile

    profiles = {
        "vl-vllm": ModelProfile(
            name="vl-vllm", model="vl", base_url="http://up/v1", api_key="k", runtime="vllm"
        ),
        "vl-llama": ModelProfile(
            name="vl-llama", model="vl", base_url="http://up/v1", api_key="k", runtime="llamacpp"
        ),
    }
    monkeypatch.setattr(
        "docie_bench.chat_api.resolve_extraction_profile",
        lambda *, model_profile=None, **_: profiles[model_profile],
    )
    sent: list[dict[str, Any]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        message = {"role": "assistant", "content": "ok"}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    configure_http_transport(httpx.MockTransport(upstream))
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    try:
        for model in ("vl-vllm", "vl-llama"):
            body = {"model": model, "messages": _message("https://img.example/a.png")}
            assert client.post("/v1/chat/completions", json=body).status_code == 200
        refused = {"model": "vl-vllm", "messages": _message("https://internal.example/a.png")}
        response = client.post("/v1/chat/completions", json=refused)
    finally:
        configure_http_transport(None)

    assert sent[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png")
    assert sent[1]["messages"][0]["content"][1]["image_url"]["url"] == "https://img.example/a.png"
    assert response.status_code == 400
    assert len(sent) == 2
