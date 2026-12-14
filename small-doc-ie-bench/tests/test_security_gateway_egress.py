"""Gateway egress policy, param dropping and full outbound masking."""

from __future__ import annotations

import ipaddress
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from docie_bench.platform.security import gateway, gateway_egress
from docie_bench.platform.security.gateway_egress import EgressError, check_url
from tests.test_security_gateway import (
    ACME,
    EMAIL,
    PUBLIC_IP,
    Recorder,
    _openai_answer,
    _upstream,
    client,
    public_dns,
)

__all__ = ["client", "public_dns"]


def _resolves_to(monkeypatch: pytest.MonkeyPatch, address: str) -> None:
    monkeypatch.setattr(gateway_egress, "resolve", lambda host: [ipaddress.ip_address(address)])


@pytest.mark.parametrize(
    "address",
    ["10.0.0.7", "127.0.0.1", "169.254.169.254", "100.64.1.1", "::1", "::ffff:192.168.1.5"],
)
def test_private_loopback_metadata_and_cgnat_addresses_are_refused(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    monkeypatch.setenv(gateway_egress.ALLOWLIST_ENV, "*.example.com")
    _resolves_to(monkeypatch, address)
    with pytest.raises(EgressError, match="private or reserved|loopback or link-local"):
        check_url("https://llm.example.com/v1")


def test_scheme_allowlist_and_builtin_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gateway_egress.ALLOWLIST_ENV, "*.example.com, llm.partner.io")
    _resolves_to(monkeypatch, "93.184.216.34")
    with pytest.raises(EgressError, match="https"):
        check_url("http://llm.example.com/v1")
    with pytest.raises(EgressError, match="not an allowed upstream"):
        check_url("https://evil.test/v1")
    with pytest.raises(EgressError, match="not an allowed upstream"):
        check_url("https://example.com/v1")
    assert check_url("https://a.b.example.com/v1") .host == "a.b.example.com"
    assert check_url("https://llm.partner.io/v1") .host == "llm.partner.io"
    monkeypatch.delenv(gateway_egress.ALLOWLIST_ENV)
    assert check_url("https://api.anthropic.com/v1") .host == "api.anthropic.com"


def test_save_time_and_request_time_checks(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = client.post(
        "/v1/security/gateway/upstreams",
        headers=ACME,
        json={"name": "local", "kind": "openai_compatible", "base_url": "https://10.0.0.7/v1"},
    )
    assert refused.status_code == 422

    monkeypatch.setenv(gateway_egress.ALLOWLIST_ENV, "llm.example.com")
    _resolves_to(monkeypatch, "93.184.216.34")
    _upstream(
        client, ACME, kind="openai_compatible", base_url="https://llm.example.com/v1",
        default_model="lfm2.5-350m",
    )
    recorder = Recorder(_openai_answer)
    gateway.configure_http_transport(httpx.MockTransport(recorder))
    _resolves_to(monkeypatch, "169.254.169.254")  # DNS changed after save
    response = client.post(
        "/v1/security/gateway/frontier/chat/completions",
        headers=ACME,
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "egress_refused"
    assert recorder.requests == []


def test_redirects_are_not_followed(client: TestClient) -> None:
    _upstream(client, ACME, default_model="gpt-4.1-mini")
    redirect = httpx.Response(307, headers={"location": "http://169.254.169.254/"})
    gateway.configure_http_transport(httpx.MockTransport(Recorder(redirect)))
    response = client.post(
        "/v1/security/gateway/frontier/chat/completions",
        headers=ACME,
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_redirect"


def _anthropic_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "model": json.loads(request.content)["model"],
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def test_anthropic_drops_sampling_params_the_model_rejects(client: TestClient) -> None:
    view = _upstream(client, ACME, name="claude", kind="anthropic")
    assert view["drop_unsupported_params"] is True
    recorder = Recorder(_anthropic_ok)
    gateway.configure_http_transport(httpx.MockTransport(recorder))
    body = {"temperature": 0.2, "top_p": 0.9, "messages": [{"role": "user", "content": "hi"}]}

    new = client.post(
        "/v1/security/gateway/claude/chat/completions",
        headers=ACME,
        json={**body, "model": "claude-opus-5-5"},
    )
    assert new.status_code == 200, new.text
    assert "temperature" not in recorder.sent()
    assert new.json()["adbi_gateway"]["dropped_params"] == ["temperature", "top_p"]

    old = client.post(
        "/v1/security/gateway/claude/chat/completions",
        headers=ACME,
        json={**body, "model": "claude-haiku-4-5"},
    )
    assert recorder.sent()["temperature"] == 0.2
    assert "dropped_params" not in old.json()["adbi_gateway"]


def test_rejected_sampling_param_is_surfaced(client: TestClient) -> None:
    _upstream(client, ACME, name="claude", kind="anthropic", drop_unsupported_params=False)
    error = {"type": "error", "error": {"message": "temperature is not supported for this model"}}
    gateway.configure_http_transport(httpx.MockTransport(Recorder(httpx.Response(400, json=error))))
    response = client.post(
        "/v1/security/gateway/claude/chat/completions",
        headers=ACME,
        json={"model": "claude-opus-5-5", "temperature": 0.2,
              "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "unsupported_parameter"
    assert "drop_unsupported_params" in response.json()["error"]["message"]


def test_every_outgoing_text_field_is_masked(client: TestClient) -> None:
    _upstream(client, ACME, default_model="gpt-4.1-mini")
    recorder = Recorder(_openai_answer)
    gateway.configure_http_transport(httpx.MockTransport(recorder))
    image = f"https://cdn.acme.fr/scan.png?owner={EMAIL}&size=2"
    tool: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": "notify",
            "description": f"Notify {EMAIL}",
            "parameters": {
                "type": "object",
                "properties": {"to": {"type": "string", "description": f"e.g. {EMAIL}"}},
            },
        },
    }
    response = client.post(
        "/v1/security/gateway/frontier/chat/completions",
        headers=ACME,
        json={
            "user": EMAIL,
            "metadata": {"contact": EMAIL, "ticket": "T-42"},
            "tools": [tool],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this"},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    sent = recorder.sent()
    assert EMAIL not in json.dumps(sent)
    assert sent["user"] == "[EMAIL_1]"
    assert sent["metadata"] == {"contact": "[EMAIL_1]", "ticket": "T-42"}
    assert sent["tools"][0]["function"]["description"] == "Notify [EMAIL_1]"
    url = sent["messages"][0]["content"][1]["image_url"]["url"]
    assert url == "https://cdn.acme.fr/scan.png?size=2"


def test_operator_cidrs_allow_private_hosts_but_never_loopback_or_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        gateway_egress.CIDRS_ENV, "10.20.0.0/16, 10.30.0.0/16;http, 127.0.0.0/8, 169.254.0.0/16"
    )
    _resolves_to(monkeypatch, "10.20.1.5")
    assert check_url("https://vllm.cluster.local/v1").address == "10.20.1.5"
    with pytest.raises(EgressError, match="https"):
        check_url("http://vllm.cluster.local/v1")
    _resolves_to(monkeypatch, "10.30.0.9")
    assert check_url("http://tgi.cluster.local/v1").scheme == "http"
    _resolves_to(monkeypatch, "10.40.0.1")
    with pytest.raises(EgressError, match="not listed"):
        check_url("https://other.cluster.local/v1")
    for address in ("127.0.0.1", "169.254.169.254"):
        _resolves_to(monkeypatch, address)
        with pytest.raises(EgressError, match="loopback or link-local"):
            check_url("https://sneaky.cluster.local/v1")


def test_forward_connects_to_the_validated_address(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(gateway_egress.ALLOWLIST_ENV, "llm.example.com")
    _upstream(
        client, ACME, kind="openai_compatible", base_url="https://llm.example.com/v1",
        default_model="lfm2.5-350m",
    )
    recorder = Recorder(_openai_answer)
    gateway.configure_http_transport(httpx.MockTransport(recorder))
    lookups: list[str] = []

    def resolve_once(host: str) -> list[Any]:
        lookups.append(host)
        return [ipaddress.ip_address(PUBLIC_IP)]

    monkeypatch.setattr(gateway_egress, "resolve", resolve_once)
    response = client.post(
        "/v1/security/gateway/frontier/chat/completions",
        headers=ACME,
        json={"messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200, response.text
    sent = recorder.requests[-1]
    assert sent.url.host == PUBLIC_IP
    assert sent.headers["host"] == "llm.example.com"
    assert sent.extensions["sni_hostname"] == "llm.example.com"
    assert lookups == ["llm.example.com"]
