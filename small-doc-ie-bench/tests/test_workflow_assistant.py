"""Workflow assistant: plan compiler, deterministic repairs, the repair loop,
model selection, the gateway path for frontier models, and the SSE route."""

from __future__ import annotations

import asyncio
import ipaddress
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from docie_bench.platform.workflows import assistant, assistant_eval, assistant_prompts
from docie_bench.platform.workflows.assistant import (
    AssistantError,
    AssistantRequest,
    ModelReply,
    compile_plan,
    evaluate,
)
from docie_bench.platform.workflows.contracts import WorkflowSpec
from docie_bench.platform.workflows.templates import TEMPLATES, get_template

KINDS = assistant_prompts.catalog()

VALID_PLAN = {
    "name": "Invoice approval",
    "summary": "Extract the invoice, then approve large amounts or send the rest to the ERP.",
    "steps": [
        {"id": "parse", "kind": "parse", "after": [], "params": {}},
        {"id": "extract", "kind": "extract", "params": {"input": "{{steps.parse.output}}"}},
        {
            "id": "approve", "kind": "agent", "after": ["extract"],
            "only_if": "{{steps.extract.output.data.total}} > 10000",
            "params": {"input": "Approve {{steps.extract.output.data}}"},
        },
        {
            "id": "erp", "kind": "deliver", "after": ["extract"],
            "only_if": "{{steps.extract.output.data.total}} <= 10000",
            "params": {"payload": "{{steps.extract.output.data}}"},
        },
    ],
}
# Reads a step that runs later: only the model can fix that.
INVALID_PLAN = {
    "name": "x", "summary": "",
    "steps": [
        {"id": "summary", "kind": "chat", "params": {"prompt": "Sum up {{steps.extract.output}}"}},
        {"id": "extract", "kind": "extract", "params": {}},
    ],
}


class FakeModel:
    source = "local"
    name = "lfm2.5-350m"
    constrained = True

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    async def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> ModelReply:
        self.calls.append(messages)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return ModelReply(
            content=text, prompt_tokens=100, completion_tokens=50, finish_reason="stop"
        )


Events = list[tuple[str, dict[str, Any]]]


def _events(request: AssistantRequest, model: Any, current: Any = None) -> Events:
    async def collect() -> Events:
        return [event async for event in assistant.run(request, model, current)]

    return asyncio.run(collect())


ASK = "Parse an invoice; approve above 10k, else send to the ERP."


def _request(text: str = ASK, **kw: Any) -> AssistantRequest:
    return AssistantRequest.model_validate({"messages": [{"role": "user", "content": text}], **kw})


# --- compiler -----------------------------------------------------------------


def test_compiler_repairs_kinds_params_refs_and_conditions() -> None:
    plan = {
        "name": "Invoice Approval", "summary": "",
        "steps": [
            {"id": "Parse", "kind": "ocr", "params": {}},
            {"id": "extract", "kind": "extract", "params": {"text": "{{parse.output}}", "temp": 1}},
            {"id": "approve", "kind": "agent", "after": ["extract"],
             "only_if": "extract.data.total > 10000", "params": {}},
            {"id": "notify", "kind": "webhook", "after": [],
             "params": {"body": "{{steps.approve.output}}"}},
        ],
    }

    compiled = compile_plan(plan, KINDS)
    steps = {s["id"]: s for s in compiled.payload["steps"]}

    assert compiled.payload["name"] == "invoice-approval"
    assert steps["parse"]["kind"] == "parse"
    assert steps["parse"]["params"] == {"document": "{{input.file}}"}
    assert steps["extract"]["params"] == {"input": "{{steps.parse.output}}"}
    assert steps["approve"]["when"] == "{{steps.extract.output.data.total}} > 10000"
    assert steps["notify"]["kind"] == "http"
    assert steps["notify"]["needs"] == ["approve"]  # it reads approve
    problems = evaluate(compiled.payload, KINDS)
    assert {(p.step, p.param, p.fixable) for p in problems} == {
        ("extract", "schema", "user"), ("extract", "model", "user"),
        ("approve", "name", "user"), ("notify", "url", "user"),
    }


def test_every_template_round_trips_through_plan_and_keeps_long_values() -> None:
    for template in TEMPLATES:
        plan = assistant_prompts.spec_to_plan(template.workflow)
        compiled = compile_plan(plan, KINDS, template.workflow)
        assert evaluate(compiled.payload, KINDS) == [], template.id
        assert [s["params"] for s in compiled.payload["steps"]] == [
            s.params for s in template.workflow.steps
        ]


def test_malformed_condition_is_a_model_problem() -> None:
    plan = {"name": "x", "summary": "", "steps": [
        {"id": "parse", "kind": "parse", "params": {}},
        {"id": "guard", "kind": "guardrails",
         "only_if": "{{steps.parse.output.page_count}} >", "params": {}},
    ]}
    problems = evaluate(compile_plan(plan, KINDS).payload, KINDS)
    assert [(p.step, p.fixable) for p in problems] == [("guard", "model")]


def test_branches_without_after_are_siblings_and_the_next_step_joins_them() -> None:
    plan = {"name": "x", "summary": "", "steps": [
        {"id": "extract", "kind": "extract", "after": [], "params": {}},
        {"id": "approve", "kind": "agent", "only_if": "{{steps.extract.output.data.total}} > 10000",
         "params": {}},
        {"id": "erp", "kind": "deliver", "only_if": "{{steps.extract.output.data.total}} <= 10000",
         "params": {}},
        {"id": "log", "kind": "http", "params": {}},
    ]}
    needs = {s["id"]: s["needs"] for s in compile_plan(plan, KINDS).payload["steps"]}
    assert needs == {
        "extract": [], "approve": ["extract"], "erp": ["extract"], "log": ["approve", "erp"],
    }


def test_invented_names_and_urls_are_left_for_the_user() -> None:
    plan = {"name": "x", "summary": "", "steps": [
        {"id": "send", "kind": "deliver", "params": {"connector": "erp-prod"}},
        {"id": "hook", "kind": "http", "params": {"url": "https://hooks.example.com/x"}},
        {"id": "mail", "kind": "deliver", "params": {"connector": "finance-mail"}},
    ]}
    compiled = compile_plan(plan, KINDS, mentioned="send it through finance-mail")
    params = {s["id"]: s["params"] for s in compiled.payload["steps"]}
    assert "connector" not in params["send"]
    assert "url" not in params["hook"]
    assert params["mail"]["connector"] == "finance-mail"
    todo = {(p.step, p.param, p.fixable) for p in evaluate(compiled.payload, KINDS)}
    assert {("send", "connector", "user"), ("hook", "url", "user")} <= todo


def test_unchanged_conditional_chain_keeps_its_order_on_edit() -> None:
    current = WorkflowSpec.model_validate({"name": "chain", "steps": [
        {"id": "a", "kind": "parse", "params": {"document": "{{input.file}}"}},
        {"id": "b", "kind": "guardrails", "needs": ["a"],
         "when": "{{steps.a.output.page_count}} > 1", "params": {"input": "{{steps.a.output}}"}},
        {"id": "c", "kind": "pii_detect", "needs": ["b"],
         "when": "{{steps.a.output.page_count}} > 2", "params": {"input": "{{steps.a.output}}"}},
    ]})
    plan = assistant_prompts.spec_to_plan(current)
    compiled = compile_plan(plan, KINDS, current, mentioned="")
    assert [s["needs"] for s in compiled.payload["steps"]] == [[], ["a"], ["b"]]


def test_unchanged_short_inline_schema_is_kept_on_edit() -> None:
    schema = json.dumps({"document_type": "invoice", "fields": []})
    current = WorkflowSpec.model_validate({"name": "inv", "steps": [
        {"id": "extract", "kind": "extract",
         "params": {"schema": schema, "input": "{{input.text}}"}},
    ]})
    plan = assistant_prompts.spec_to_plan(current)
    assert plan["steps"][0]["params"]["schema"] == schema  # short: shown literally
    mentioned = ("edit it " + current.model_dump_json()).lower()
    compiled = compile_plan(plan, KINDS, current, mentioned=mentioned)
    assert compiled.payload["steps"][0]["params"]["schema"] == schema


def test_prompt_and_schema_come_from_the_live_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    from docie_bench.platform.workflows import step_catalog

    extra = step_catalog.StepKindInfo(
        kind="delay", label="Delay", category="integration", description="Wait a while.",
        params=[step_catalog.StepParam(name="seconds", type="integer", required=True)],
    )
    monkeypatch.setattr(step_catalog, "STEP_CATALOG", [*step_catalog.STEP_CATALOG, extra])
    assert "- delay: Wait a while. params: seconds* (integer)" in assistant_prompts.system_prompt()
    variants = assistant_prompts.plan_schema()["properties"]["steps"]["items"]["anyOf"]
    assert variants[-1]["properties"]["kind"]["enum"] == ["delay"]


# --- repair loop ----------------------------------------------------------------


def test_invalid_plan_is_repaired_on_the_second_attempt_and_events_are_ordered() -> None:
    model = FakeModel(INVALID_PLAN, VALID_PLAN)

    events = _events(_request(), model)

    names = [name for name, _ in events]
    assert names == [
        "status", "status", "status", "status", "spec", "explanation", "problems", "usage", "done",
    ]
    phases = [d["phase"] for n, d in events if n == "status"]
    assert phases == ["thinking", "validating", "repairing", "validating"]
    repair = model.calls[1][-1]["content"]
    assert "does not name an earlier step" in repair
    usage = dict(events)["usage"]
    assert usage["attempts"] == 2
    assert usage["valid_first_try"] is False
    assert usage["final_valid"] is True
    assert usage["complete"] is False  # schema, model, agent, connector left to the user
    todo = dict(events)["explanation"]["todo"]
    assert {(t["step"], t["param"]) for t in todo} >= {("erp", "connector"), ("approve", "name")}
    spec = dict(events)["spec"]
    assert spec["changes"]["added"] == ["parse", "extract", "approve", "erp"]
    # Repairs never ask the model for values only the user knows.
    assert "connector" not in repair


def test_gives_up_after_max_repairs_and_reports_problems() -> None:
    model = FakeModel(INVALID_PLAN, "sorry, I cannot do JSON")

    events = _events(_request(options={"max_repairs": 2}), model)

    assert len(model.calls) == 3
    usage = dict(events)["usage"]
    assert usage["attempts"] == 3
    assert usage["final_valid"] is False
    problems = dict(events)["problems"]["problems"]
    assert any(p["fixable"] == "model" and p["step"] == "summary" for p in problems)


def test_edit_keeps_ids_and_elided_values_and_reports_the_diff() -> None:
    template = get_template("invoice-intake")
    assert template is not None
    current = template.workflow
    plan = assistant_prompts.spec_to_plan(current)
    plan["steps"].insert(2, {"id": "mask", "kind": "anonymize", "after": ["extract"], "params": {}})
    plan["steps"][3]["after"] = ["mask"]
    model = FakeModel(plan)

    events = dict(_events(_request("Add a PII masking step before the check."), model, current))

    sent = model.calls[0][-1]["content"]
    assert assistant_prompts.KEPT in sent
    assert "supplier_vat_number" not in sent
    spec = events["spec"]
    assert spec["changes"] == {"added": ["mask"], "removed": [], "changed": ["check"]}
    extract = next(s for s in spec["spec"]["steps"] if s["id"] == "extract")
    assert extract["params"]["schema"] == current.steps[1].params["schema"]
    assert spec["spec"]["name"] == "invoice-intake"


# --- model selection --------------------------------------------------------------


def _record(name: str, model: str, context: int | None = None) -> Any:
    launch = SimpleNamespace(model=model, context_length=context)
    return SimpleNamespace(spec=SimpleNamespace(name=name, launch=launch))


@pytest.fixture
def deployments(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    records = [
        _record("bge-m3", "/m/bge-m3-q8_0.gguf"),
        _record("nuextract3", "/m/nuextract3-q4_k_m.gguf"),
        _record("lfm2.5-350m", "/m/LFM2.5-350M-Q8_0.gguf", 32768),
        _record("lfm3-1.7b", "/m/LFM3-1.7B-Q4_K_M.gguf", 8192),
    ]
    families = {
        "bge-m3": "embedding", "nuextract3": "nuextract3",
        "lfm2.5-350m": "lfm2", "lfm3-1.7b": "lfm3",
    }
    monkeypatch.setattr(assistant, "_live_records", lambda: records)
    monkeypatch.setattr(assistant, "_family_of", lambda name, alias=None: families.get(name))
    monkeypatch.delenv(assistant.MODEL_ENV, raising=False)
    return records


def test_lists_only_chat_models_and_prefers_lfm3(
    deployments: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(assistant, "frontier_models", lambda tenant: [])
    listed = assistant.list_models(SimpleNamespace())  # type: ignore[arg-type]
    assert [m["deployment"] for m in listed["local"]] == ["lfm2.5-350m", "lfm3-1.7b"]
    assert listed["default"] == {"source": "local", "deployment": "lfm3-1.7b"}
    assert listed["local"][1]["params_b"] == 1.7
    assert listed["local"][1]["recommended"]

    monkeypatch.setenv(assistant.MODEL_ENV, "lfm2.5")
    assert assistant.pick_default(assistant.local_chat_models())["deployment"] == "lfm2.5-350m"  # type: ignore[index]


def test_largest_model_wins_without_lfm3_and_none_is_a_409(deployments: list[Any]) -> None:
    deployments.pop()
    deployments.append(_record("spark-2.6b", "/m/Spark-X2.5-2.6B.gguf"))
    assert assistant.pick_default(assistant.local_chat_models())["deployment"] == "spark-2.6b"  # type: ignore[index]

    deployments.clear()
    with pytest.raises(AssistantError) as raised:
        asyncio.run(assistant.resolve_model(assistant.LocalChoice(), SimpleNamespace()))  # type: ignore[arg-type]
    assert raised.value.status_code == 409
    assert raised.value.action == "catalog"


def test_local_model_sends_the_plan_schema_without_thinking() -> None:
    from docie_bench.agents.api import configure_http_transport
    from docie_bench.llm.model_profiles import ModelProfile

    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        choice = {"message": {"content": json.dumps(VALID_PLAN)}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    configure_http_transport(httpx.MockTransport(handler))
    profile = ModelProfile(name="lfm2.5-350m", model="lfm2.5-350m", base_url="http://node:8080/v1",
                           api_key="x", max_tokens=900)
    tenant: Any = SimpleNamespace(tenant_id="t", api_key_id=None)
    model = assistant.LocalModel(profile, tenant, "lfm2.5-350m")
    messages = [{"role": "user", "content": "hi"}]
    try:
        reply = asyncio.run(model.generate(messages, assistant_prompts.plan_schema()))
    finally:
        configure_http_transport(None)
    assert json.loads(reply.content)["steps"][0]["id"] == "parse"
    body = sent[0]
    assert body["response_format"]["type"] == "json_schema"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == assistant.MIN_OUTPUT_TOKENS


# --- routes -----------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    from docie_bench.platform.security import gateway, gateway_egress
    from docie_bench.security import get_quota_manager
    from docie_bench.settings import get_settings
    from docie_bench.storage.db import dispose_engine, init_engine

    public = [ipaddress.ip_address("93.184.216.34")]
    monkeypatch.setattr(gateway_egress, "resolve", lambda host: public)
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("API_KEYS", "k-acme:acme")
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    get_settings.cache_clear()
    get_quota_manager.cache_clear()
    init_engine(f"sqlite:///{tmp_path / 'assistant.db'}")
    from docie_bench.api import app

    with TestClient(app) as test_client:
        yield test_client
    gateway.configure_http_transport(None)
    dispose_engine()
    get_settings.cache_clear()
    get_quota_manager.cache_clear()


ACME = {"X-API-Key": "k-acme"}
EMAIL = "jane.doe@acme.fr"


def test_frontier_request_goes_through_the_privacy_gateway(client: TestClient) -> None:
    from docie_bench.platform.security import gateway

    created = client.post(
        "/v1/security/gateway/upstreams", headers=ACME,
        json={"name": "claude", "kind": "anthropic", "api_key": "sk-ant-secret",
              "allowed_models": ["claude-sonnet-5-5", "claude-opus-5-5"]},
    )
    assert created.status_code == 201, created.text
    outbound: list[dict[str, Any]] = []

    def anthropic(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        outbound.append(body)
        return httpx.Response(200, json={
            "id": "msg_1", "model": body["model"], "stop_reason": "tool_use",
            "content": [
                {"type": "tool_use", "id": "t1", "name": assistant.PLAN_TOOL, "input": VALID_PLAN}
            ],
            "usage": {"input_tokens": 900, "output_tokens": 300},
        })

    gateway.configure_http_transport(httpx.MockTransport(anthropic))
    listed = client.get("/v1/workflows/assistant/models", headers=ACME).json()
    assert [m["model"] for m in listed["frontier"]] == ["claude-sonnet-5-5", "claude-opus-5-5"]

    response = client.post("/v1/workflows/assistant", headers=ACME, json={
        "messages": [{"role": "user", "content": f"Approve above 10k; mail {EMAIL} otherwise."}],
        "model": {"source": "frontier", "upstream": "claude"},
        "stream": False,
    })

    assert response.status_code == 200, response.text
    sent = outbound[0]
    assert sent["model"] == "claude-sonnet-5-5"
    assert EMAIL not in json.dumps(sent)
    assert "[EMAIL_1]" in sent["messages"][-1]["content"][0]["text"]
    assert sent["tool_choice"] == {"type": "tool", "name": assistant.PLAN_TOOL}
    result = response.json()
    assert result["usage"]["source"] == "frontier"
    assert result["usage"]["final_valid"] is True
    steps = result["spec"]["spec"]["steps"]
    assert [s["id"] for s in steps] == ["parse", "extract", "approve", "erp"]


def test_missing_upstream_and_missing_local_model_fail_before_streaming(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docie_bench.platform.security import gateway

    def never(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a local request must never reach a frontier provider")

    gateway.configure_http_transport(httpx.MockTransport(never))
    monkeypatch.setattr(assistant, "_live_records", lambda: [])
    body = {"messages": [{"role": "user", "content": "Parse an invoice."}]}

    local = client.post("/v1/workflows/assistant", headers=ACME, json=body)
    frontier = client.post("/v1/workflows/assistant", headers=ACME,
                           json={**body, "model": {"source": "frontier", "upstream": "nope"}})

    assert local.status_code == 409
    assert local.json()["detail"]["code"] == "no_local_model"
    assert frontier.status_code == 404
    assert frontier.json()["detail"]["action"] == "gateway"


def test_sse_stream_carries_events_in_order(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_resolve(choice: Any, tenant: Any) -> FakeModel:
        return FakeModel(VALID_PLAN)

    monkeypatch.setattr(assistant, "resolve_model", fake_resolve)
    with client.stream("POST", "/v1/workflows/assistant", headers=ACME, json={
        "messages": [{"role": "user", "content": "Parse an invoice."}],
        "current_spec": {"name": "", "steps": []},
    }) as response:
        assert response.status_code == 200
        events = [line[7:] for line in response.iter_lines() if line.startswith("event: ")]
    assert events == ["status", "status", "spec", "explanation", "problems", "usage", "done"]


# --- eval -------------------------------------------------------------------------


def test_eval_scores_cases_against_a_scripted_model() -> None:
    case = next(c for c in assistant_eval.CASES if c.id == "invoice-approval")

    async def call(body: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        request = AssistantRequest.model_validate(body)
        async for name, data in assistant.run(request, FakeModel(VALID_PLAN)):
            result[name] = data
        return result

    rows = asyncio.run(assistant_eval.run_cases(call, {"source": "local"}, cases=(case,)))
    assert rows[0]["checks_passed"]
    assert rows[0]["valid_first_try"]
    summary = assistant_eval.summarize(rows)
    assert summary["final_valid"] == 1.0
    assert summary["mean_attempts"] == 1
    assert assistant_eval.check(case, {"steps": [{"id": "a", "kind": "parse"}]}) == [
        "missing extract", "missing agent|chat|http|deliver",
        "extract not before agent|chat|http|deliver", "0 conditional steps, expected 2",
    ]
    assert len(assistant_eval.CASES) == 25


# --- prefill ------------------------------------------------------------------

MATCH_PLAN = {
    "name": "Invoice and order match",
    "summary": "Compare the invoice with its purchase order.",
    "steps": [
        {"id": "parse_invoice", "kind": "parse", "after": [], "params": {}},
        {"id": "parse_order", "kind": "parse", "after": [], "params": {}},
        {"id": "invoice_data", "kind": "extract", "after": ["parse_invoice"],
         "params": {"schema": "invoice", "input": "{{steps.parse_invoice.output}}"}},
        {"id": "order_data", "kind": "extract", "after": ["parse_order"],
         "params": {"input": "{{steps.parse_order.output}}"}},
        {"id": "match", "kind": "chat", "after": ["invoice_data", "order_data"],
         "params": {"prompt": "Compare {{steps.invoice_data.output}} "
                              "with {{steps.order_data.output}}"}},
        {"id": "match_result", "kind": "extract", "after": ["match"],
         "params": {"input": "{{steps.match.output}}"}},
    ],
}


def _stock() -> Any:
    from docie_bench.platform.workflows.assistant_prefill import Inventory

    return Inventory(
        models={
            "chat": ["lfm3-1.7b-63aac1"],
            "extract": ["nuextract3", "lfm3-1.7b-63aac1"],
            "embed": [],
        },
        schemas=["identity_card", "invoice", "purchase_order"],
    )


def _run_with(stock: Any, plan: dict[str, Any] = MATCH_PLAN) -> dict[str, Any]:
    async def collect() -> Events:
        return [
            e async for e in assistant.run(_request("Match invoice and order"), FakeModel(plan),
                                           stock=stock)
        ]

    return dict(asyncio.run(collect()))


def test_models_and_schemas_are_filled_from_what_the_platform_runs() -> None:
    events = _run_with(_stock())

    params = {s["id"]: s["params"] for s in events["spec"]["spec"]["steps"]}
    assert params["invoice_data"]["model"] == "nuextract3"
    assert params["order_data"]["model"] == "nuextract3"
    assert params["order_data"]["schema"] == "purchase_order"
    assert params["match"]["model"] == "lfm3-1.7b-63aac1"
    filled = {(f["step"], f["param"]) for f in events["spec"]["prefilled"]}
    assert ("order_data", "schema") in filled
    # No schema is named like "match_result": left for the user, nothing invented.
    todo = {(t["step"], t["param"]) for t in events["explanation"]["todo"]}
    assert todo == {("match_result", "schema")}


def test_nothing_is_filled_when_nothing_matching_runs() -> None:
    from docie_bench.platform.workflows.assistant_prefill import Inventory

    events = _run_with(Inventory(models={}, schemas=["identity_card"]))

    assert events["spec"]["prefilled"] == []
    todo = {(t["step"], t["param"]) for t in events["explanation"]["todo"]}
    assert ("match", "model") in todo
    assert ("order_data", "schema") in todo


VOICE_PLAN = {
    "name": "Voicemail summary",
    "summary": "Transcribe a voicemail, then summarize it.",
    "steps": [
        {"id": "transcript", "kind": "transcribe", "after": [],
         "params": {"audio": "{{input.document}}"}},
        {"id": "summary", "kind": "chat", "after": ["transcript"],
         "params": {"prompt": "Summarize {{steps.transcript.output.text}}"}},
    ],
}


def test_a_transcribe_step_gets_a_speech_model_never_a_chat_model() -> None:
    from docie_bench.platform.workflows.assistant_prefill import Inventory

    stock = Inventory(
        models={"chat": ["lfm3-1.7b-63aac1"], "transcribe": ["cohere-transcribe-nano-a1b2c3"]},
        schemas=[],
    )

    events = _run_with(stock, VOICE_PLAN)

    params = {s["id"]: s["params"] for s in events["spec"]["spec"]["steps"]}
    assert params["transcript"]["model"] == "cohere-transcribe-nano-a1b2c3"
    assert params["summary"]["model"] == "lfm3-1.7b-63aac1"


def test_a_transcribe_step_stays_empty_without_a_speech_model() -> None:
    from docie_bench.platform.workflows.assistant_prefill import Inventory

    events = _run_with(Inventory(models={"chat": ["lfm3-1.7b-63aac1"]}, schemas=[]), VOICE_PLAN)

    todo = {(t["step"], t["param"]) for t in events["explanation"]["todo"]}
    assert ("transcript", "model") in todo


def test_a_minted_speech_deployment_is_found_through_its_served_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from docie_bench.platform.workflows import assistant_prefill
    from docie_bench.serving import profile_resolver

    def record(name: str, alias: str) -> Any:
        return SimpleNamespace(
            spec=SimpleNamespace(name=name, launch=SimpleNamespace(alias=alias, model=alias,
                                                                   context_length=4096))
        )

    families = {"cohere-transcribe-nano": "transcription", "lfm3-1.7b": "lfm3"}
    monkeypatch.setattr(profile_resolver, "_store_family", families.get)
    monkeypatch.setattr(profile_resolver, "_catalog_family", lambda name: None)
    monkeypatch.setattr(assistant, "_live_records", lambda: [
        record("cohere-transcribe-nano-a1b2c3", "cohere-transcribe-nano"),
        record("lfm3-1.7b-63aac1", "lfm3-1.7b"),
    ])

    stock = assistant_prefill.inventory()

    assert stock.models["transcribe"] == ["cohere-transcribe-nano-a1b2c3"]
    assert "cohere-transcribe-nano-a1b2c3" not in stock.models["chat"]
    assert stock.models["chat"] == ["lfm3-1.7b-63aac1"]
