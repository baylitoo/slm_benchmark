"""Platform MCP server (#702): tools proxy the platform API over a mocked transport."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.server.mcpserver import MCPServer
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import TextResourceContents
from starlette.testclient import TestClient

from docie_bench.platform.mcp.client import PlatformConfig
from docie_bench.platform.mcp.server import build_server, read_document

BASE = "http://adbi.test"
EXPECTED_TOOLS = {
    "extract_document",
    "parse_document",
    "detect_pii",
    "anonymize_text",
    "deanonymize_text",
    "check_prompt",
    "search_collection",
    "ask_collection",
    "run_workflow",
    "get_run",
    "chat_small_model",
    "embed_texts",
    "list_capabilities",
}


class Recorder:
    def __init__(self, routes: dict[tuple[str, str], httpx.Response]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.routes.get(
            (request.method, request.url.path), httpx.Response(404, json={"detail": "Not Found"})
        )


def _server(recorder: Recorder, **kw: Any) -> MCPServer:
    config = PlatformConfig(base_url=BASE, api_key="sk-env")
    return build_server(config=config, transport=httpx.MockTransport(recorder), **kw)


@asynccontextmanager
async def _session(server: MCPServer) -> AsyncIterator[ClientSession]:
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        low = server._lowlevel_server
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                lambda: low.run(*server_streams, low.create_initialization_options())
            )
            async with ClientSession(*client_streams) as session:
                await session.initialize()
                yield session
            tg.cancel_scope.cancel()


def _text(result: Any) -> str:
    return "".join(getattr(block, "text", "") for block in result.content)


@pytest.mark.anyio
async def test_lists_all_tools_and_proxies_pii_detect_with_the_api_key() -> None:
    recorder = Recorder(
        {
            ("POST", "/v1/security/pii/detect"): httpx.Response(
                200, json={"results": [{"index": 0, "spans": [], "counts": {"EMAIL": 1}}]}
            )
        }
    )
    async with _session(_server(recorder)) as session:
        tools = await session.list_tools()
        result = await session.call_tool(
            "detect_pii", {"text": "mail jane@acme.fr", "entity_types": ["EMAIL"]}
        )

    assert {tool.name for tool in tools.tools} == EXPECTED_TOOLS
    assert not result.is_error
    assert json.loads(_text(result))["results"][0]["counts"] == {"EMAIL": 1}
    sent = recorder.requests[0]
    assert sent.headers["X-API-Key"] == "sk-env"
    assert json.loads(sent.content) == {
        "text": "mail jane@acme.fr",
        "min_score": 0.0,
        "entity_types": ["EMAIL"],
    }


@pytest.mark.anyio
async def test_unmounted_route_is_a_clean_tool_error_but_a_real_404_keeps_its_detail() -> None:
    recorder = Recorder(
        {
            ("GET", "/v1/workflows/runs/run-missing"): httpx.Response(
                404, json={"detail": "run 'run-missing' not found"}
            )
        }
    )
    async with _session(_server(recorder)) as session:
        stub = await session.call_tool(
            "search_collection", {"collection": "claims", "query": "deductible"}
        )
        missing = await session.call_tool("get_run", {"run_id": "run-missing"})

    assert stub.is_error
    assert "Collection search is not available on this ADBI platform" in _text(stub)
    assert "list_capabilities" in _text(stub)
    assert missing.is_error
    assert "run 'run-missing' not found" in _text(missing)


@pytest.mark.anyio
async def test_parse_document_uploads_multipart_markdown_only() -> None:
    recorder = Recorder(
        {
            ("POST", "/v1/documents/parse"): httpx.Response(
                200, json={"strategy": "paddleocr", "page_count": 1, "markdown": "# Invoice"}
            )
        }
    )
    payload = base64.b64encode(b"%PDF-1.7 fake").decode()
    async with _session(_server(recorder, allow_local_files=False)) as session:
        result = await session.call_tool(
            "parse_document", {"content_base64": payload, "filename": "invoice.pdf", "pages": "1"}
        )
        refused = await session.call_tool("parse_document", {"file_path": "C:/secrets.pdf"})

    assert not result.is_error
    sent = recorder.requests[0]
    assert sent.headers["content-type"].startswith("multipart/form-data")
    body = sent.content
    assert b'name="formats"\r\n\r\nmarkdown\r\n' in body
    assert b'name="pages"\r\n\r\n1\r\n' in body
    assert b'filename="invoice.pdf"' in body
    assert b"%PDF-1.7 fake" in body
    assert refused.is_error
    assert "file_path is disabled" in _text(refused)


@pytest.mark.anyio
async def test_extract_with_a_saved_schema_sends_it_as_a_dynamic_schema() -> None:
    spec = {"fields": [{"name": "policy_number", "type": "string"}]}
    recorder = Recorder(
        {
            ("GET", "/v1/studio/schemas/dynamic/claim_form"): httpx.Response(
                200, json={"name": "claim_form", "spec": spec}
            ),
            ("POST", "/v1/extract/text"): httpx.Response(
                200, json={"result": {"policy_number": "POL-123"}, "model_profile": "nuextract3"}
            ),
        }
    )
    async with _session(_server(recorder)) as session:
        result = await session.call_tool(
            "extract_document",
            {
                "text": "Policy POL-123",
                "dynamic_schema_name": "claim_form",
                "model_profile": "nuextract3",
            },
        )

    assert not result.is_error
    body = json.loads(recorder.requests[1].content)
    assert body["schema_mode"] == "dynamic"
    assert body["dynamic_schema"] == spec
    assert body["model_profile"] == "nuextract3"


@pytest.mark.anyio
async def test_loading_model_and_unreachable_platform_are_actionable_errors() -> None:
    loading = Recorder(
        {
            ("POST", "/v1/chat/completions"): httpx.Response(
                202, json={"status": "loading", "eta_seconds": 30}
            )
        }
    )

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with _session(_server(loading)) as session:
        busy = await session.call_tool("chat_small_model", {"prompt": "hi", "model": "lfm2.5-350m"})
    offline = build_server(
        config=PlatformConfig(base_url=BASE, api_key=None), transport=httpx.MockTransport(down)
    )
    async with _session(offline) as session:
        unreachable = await session.call_tool("get_run", {"run_id": "r1"})

    assert busy.is_error
    assert "still loading (about 30s)" in _text(busy)
    assert unreachable.is_error
    assert "cannot reach the ADBI platform" in _text(unreachable)


@pytest.mark.anyio
async def test_workflows_resource_reads_the_platform() -> None:
    recorder = Recorder(
        {("GET", "/v1/workflows"): httpx.Response(200, json=[{"name": "claims-intake"}])}
    )
    async with _session(_server(recorder)) as session:
        resource = await session.read_resource("adbi://workflows")

    content = resource.contents[0]
    assert isinstance(content, TextResourceContents)
    assert json.loads(content.text) == [{"name": "claims-intake"}]


def test_streamable_http_forwards_the_callers_key() -> None:
    run = {"id": "r1", "status": "succeeded"}
    recorder = Recorder({("GET", "/v1/workflows/runs/r1"): httpx.Response(200, json=run)})
    server = _server(recorder, allow_local_files=False)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "X-API-Key": "sk-caller",
    }
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "get_run", "arguments": {"run_id": "r1"}},
    }
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        init = http.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
        )
        response = http.post("/mcp", headers=headers, json=call)

    assert init.status_code == 200, init.text
    assert response.status_code == 200, response.text
    assert response.json()["result"]["isError"] is False
    assert recorder.requests[0].headers["X-API-Key"] == "sk-caller"


def test_read_document_rejects_bad_base64_and_missing_filename() -> None:
    with pytest.raises(ValueError, match="not valid base64"):
        read_document(None, "%%%", "a.pdf", allow_local_files=True)
    with pytest.raises(ValueError, match="filename"):
        read_document(None, base64.b64encode(b"x").decode(), None, allow_local_files=True)
