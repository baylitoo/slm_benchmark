from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents import transform_api
from docie_bench.platform.documents.compare import diff_texts, semantic_changes
from docie_bench.platform.documents.transform import (
    ChatReply,
    TransformError,
    join_layout,
    split_blocks,
    summarize,
    translate,
)
from docie_bench.security import TenantContext, tenant_guard

CONTRACT_V1 = (
    "Services Agreement between Acme SAS and Globex Ltd.\n\n"
    "The supplier will deliver the reports monthly.\n\n"
    "The total fee is EUR 12,000 payable within 30 days.\n\n"
    "This agreement is governed by French law."
)
CONTRACT_V2 = (
    "Services Agreement between Acme SAS and Globex Ltd.\n\n"
    "The total fee is EUR 15,000 payable within 45 days.\n\n"
    "This agreement is governed by French law.\n\n"
    "Either party may terminate with 60 days notice."
)


class FakeChat:
    def __init__(self, reply=lambda messages: "notes") -> None:
        self.calls: list[tuple[list[dict[str, str]], int]] = []
        self.reply = reply

    async def __call__(self, messages: list[dict[str, str]], max_tokens: int) -> ChatReply:
        self.calls.append((messages, max_tokens))
        return ChatReply(self.reply(messages))


def test_diff_marks_changed_removed_and_added_paragraphs() -> None:
    diff = diff_texts(CONTRACT_V1, CONTRACT_V2)
    ops = [row.op for row in diff.rows]
    assert ops.count("equal") == 2
    assert (diff.removed, diff.changed, diff.added) == (1, 1, 1)
    changed = next(r for r in diff.rows if r.op == "changed")
    assert changed.left
    assert changed.right
    assert CONTRACT_V1[changed.left.start : changed.left.end] == changed.left.text
    deleted = "".join(p.text for p in changed.inline_left if p.op == "delete")
    inserted = "".join(p.text for p in changed.inline_right if p.op == "insert")
    assert "12,000" in deleted
    assert "15,000" in inserted
    assert "30" in deleted
    assert "45" in inserted


def test_split_blocks_round_trips_and_keeps_fences_whole() -> None:
    text = "\n# Title\n\nIntro line\nsecond line\n\n\n```\ncode\n\nmore\n```\n\nEnd.\n"
    layout = split_blocks(text)
    assert join_layout(layout) == text
    assert any(s.text.startswith("```") and s.text.endswith("```") for s in layout.segments)


def test_summarize_map_reduces_long_documents_within_budget() -> None:
    paragraph = "Clause {n}: the buyer pays EUR {n},000 on delivery to the seller. " * 6
    text = "\n\n".join(paragraph.format(n=i) for i in range(40))
    chat = FakeChat()
    result = asyncio.run(summarize(text, chat, style="bullet", context_length=2048))
    assert result.chunks > 1
    assert result.calls == len(chat.calls) >= result.chunks + 1
    for messages, max_tokens in chat.calls:
        prompt_chars = sum(len(m["content"]) for m in messages)
        assert prompt_chars // 3 + max_tokens <= 2048


def test_summarize_structured_parses_key_facts() -> None:
    facts = {"title": "Services Agreement", "summary": "Acme hires Globex.", "amounts": []}
    chat = FakeChat(lambda _m: "```json\n" + json.dumps(facts) + "\n```")
    result = asyncio.run(summarize(CONTRACT_V1, chat, style="structured"))
    assert result.key_facts == facts
    assert result.summary == "Acme hires Globex."


def test_translate_reassembles_chunks_and_flags_glossary_terms() -> None:
    text = "Acme Cloud is great.\n\n```\nkeep();\n```\n\nAcme Cloud costs less."
    chat = FakeChat(lambda m: m[-1]["content"].replace("Acme Cloud", "Nuage Acme"))
    result = asyncio.run(
        translate(text, chat, target="fr", glossary=["Acme Cloud"], context_length=1000)
    )
    assert "```\nkeep();\n```" in result.translation
    assert all("keep();" not in m[-1]["content"] for m, _ in chat.calls)
    assert result.glossary[0].source_count == 2
    assert not result.glossary[0].preserved
    assert any("Acme Cloud" in w for w in result.warnings)


def test_semantic_changes_drop_unknown_hunks() -> None:
    diff = diff_texts(CONTRACT_V1, CONTRACT_V2)
    changed_id = next(r.id for r in diff.rows if r.op == "changed")
    payload = {
        "changes": [
            {"category": "amount", "description": "Fee raised to EUR 15,000",
             "before": "EUR 12,000", "after": "EUR 15,000", "hunks": [changed_id, "h99"]},
        ]
    }
    chat = FakeChat(lambda _m: json.dumps(payload))
    changes, warnings = asyncio.run(semantic_changes(diff, chat))
    assert changes[0].hunks == [changed_id]
    assert changes[0].category == "amount"
    assert warnings == []


def test_semantic_changes_ignore_non_list_hunks() -> None:
    diff = diff_texts(CONTRACT_V1, CONTRACT_V2)
    payload = {"changes": [{"description": "Fee changed", "hunks": 1}]}
    chat = FakeChat(lambda _m: json.dumps(payload))
    changes, _ = asyncio.run(semantic_changes(diff, chat))
    assert changes[0].hunks == []


def test_diff_of_long_repetitive_paragraphs_stays_fast() -> None:
    started = time.perf_counter()
    diff = diff_texts("intro\n\n" + "a" * 6000 + "1", "intro\n\n" + "a" * 6000 + "2")
    assert time.perf_counter() - started < 1.0
    assert diff.changed == 1


def test_translate_oversized_segments_keep_their_exact_separators() -> None:
    items = "\n".join(f"- Item number {i} is ready." for i in range(81))
    text = items + "\n\n" + "x" * 2500
    chat = FakeChat(lambda m: m[-1]["content"])
    result = asyncio.run(translate(text, chat, target="fr", context_length=1024))
    assert result.chunks > 2
    assert result.translation == text


def test_translate_passes_long_fenced_code_through() -> None:
    code = "```\n" + "x=1\n" * 500 + "```"
    chat = FakeChat(lambda m: m[-1]["content"])
    result = asyncio.run(translate("Intro.\n\n" + code, chat, target="fr", context_length=1024))
    assert len(chat.calls) == 1
    assert result.translation.endswith(code)


def test_translate_budgets_the_glossary_into_the_context() -> None:
    terms = [f"ProductIdentifier{i:03d}" for i in range(80)]
    text = " ".join(f"{t} ships today." for t in terms) * 3
    chat = FakeChat(lambda m: m[-1]["content"])
    asyncio.run(translate(text, chat, target="fr", glossary=terms, context_length=4096))
    for messages, max_tokens in chat.calls:
        prompt_chars = sum(len(m["content"]) for m in messages)
        assert prompt_chars // 3 + max_tokens <= 4096
    with pytest.raises(TransformError):
        asyncio.run(translate(text, chat, target="fr", glossary=terms, context_length=1024))


@pytest.fixture
def usage(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "docie_bench.chat_api._record_usage_outcome",
        lambda name, surface, *_a: rows.append((name, surface)),
    )
    return rows


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, usage: list[tuple[str, str]]) -> httpx.AsyncClient:
    profile = ModelProfile(
        name="store:lfm2.5-350m", model="lfm2.5-350m", base_url="http://node:8080/v1", api_key="x"
    )

    async def fake_resolve(model: str) -> ModelProfile:
        return profile

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Short summary."}, "finish_reason": "stop"}]},
        )

    shared = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(transform_api, "resolve_model", fake_resolve)
    monkeypatch.setattr(transform_api, "context_length_for", lambda _p: 4096)
    monkeypatch.setattr("docie_bench.agents.api._client", lambda: shared)
    monkeypatch.setattr("docie_bench.serving.recency.stamp_served_profile", lambda _n: None)
    app = FastAPI()
    app.include_router(transform_api.router)
    app.dependency_overrides[tenant_guard] = lambda: TenantContext("acme", authenticated=True)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def test_summarize_route_returns_summary_model_and_latency(
    client: httpx.AsyncClient, usage: list[tuple[str, str]]
) -> None:
    async def go() -> httpx.Response:
        files = {"file": ("contract.txt", CONTRACT_V1.encode(), "text/plain")}
        return await client.post(
            "/v1/documents/summarize", data={"model": "store:lfm2.5-350m"}, files=files
        )

    response = asyncio.run(go())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["summary"] == "Short summary."
    assert body["model"]["served_model"] == "lfm2.5-350m"
    assert body["model"]["context_length"] == 4096
    assert body["latency_ms"] >= 0
    assert body["calls"] == 1
    assert usage == [("store:lfm2.5-350m", "documents")]


def test_compare_route_without_model_is_pure_diff(client: httpx.AsyncClient) -> None:
    async def go() -> httpx.Response:
        return await client.post(
            "/v1/documents/compare", data={"text_a": CONTRACT_V1, "text_b": CONTRACT_V2}
        )

    response = asyncio.run(go())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["changes"] is None
    assert body["model"] is None
    assert body["stats"]["changed"] == 1


def test_routes_reject_missing_input(client: httpx.AsyncClient) -> None:
    async def go() -> httpx.Response:
        return await client.post("/v1/documents/translate", data={"model": "m", "target": "fr"})

    response = asyncio.run(go())
    assert response.status_code == 422
    assert "provide" in response.json()["error"]["message"]


def test_compare_keeps_the_diff_when_the_model_is_still_loading(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def loading(model: str) -> JSONResponse:
        return JSONResponse(status_code=202, content={"status": "loading", "message": "starting"})

    monkeypatch.setattr(transform_api, "resolve_model", loading)

    async def go() -> httpx.Response:
        data = {"text_a": CONTRACT_V1, "text_b": CONTRACT_V2, "model": "store:nuextract3"}
        return await client.post("/v1/documents/compare", data=data)

    response = asyncio.run(go())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["stats"]["changed"] == 1
    assert body["warnings"] == ["change summary unavailable: starting"]


def test_unsupported_upload_is_415(client: httpx.AsyncClient) -> None:
    async def go() -> httpx.Response:
        files = {"file": ("scan.docx", b"PK..", "application/octet-stream")}
        return await client.post("/v1/documents/summarize", data={"model": "m"}, files=files)

    assert asyncio.run(go()).status_code == 415
