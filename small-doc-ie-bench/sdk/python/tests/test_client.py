from __future__ import annotations

import asyncio

import httpx
import pytest
from conftest import BASE, EXTRACTION, KEY, Recorder

from adbi_platform import (
    AsyncClient,
    AuthenticationError,
    Client,
    ConflictError,
    DynamicField,
    DynamicSchema,
    InvalidRequestError,
    ModelLoadingError,
    NotFoundError,
    RateLimitError,
    ServerError,
)
from adbi_platform.models import ExtractionResult


def client(mock: Recorder, **kw: object) -> Client:
    return Client(BASE, KEY, transport=httpx.MockTransport(mock), retry_backoff=0, **kw)  # type: ignore[arg-type]


def test_extract_file_sends_key_and_multipart_and_parses(mock: Recorder, tmp_path) -> None:
    mock.add("POST", "/v1/extract/file", httpx.Response(200, json=EXTRACTION))
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(b"%PDF-1.7 test")

    result = client(mock).extract.file(pdf, schema_name="invoice", model_profile="nuextract3")

    req = mock.requests[0]
    assert req.headers["x-api-key"] == KEY
    assert b'name="file"; filename="claim.pdf"' in req.content
    assert b'name="model_profile"' in req.content
    assert b"%PDF-1.7 test" in req.content
    assert result.model_profile == "nuextract3"
    assert result.validation.valid
    assert result.flatten() == {
        "invoice_number": "INV-42",
        "total": {"amount": "120.50", "currency": "EUR"},
    }


@pytest.mark.parametrize(
    ("status", "body", "headers", "exc", "message"),
    [
        (401, {"detail": "Invalid API key"}, {}, AuthenticationError, "Invalid API key"),
        (
            422,
            {"detail": [{"loc": ["body", "text"], "msg": "field required"}]},
            {},
            InvalidRequestError,
            "body.text: field required",
        ),
        (
            404,
            {"error": {"message": "unknown model", "type": "model_not_found"}},
            {},
            NotFoundError,
            "unknown model",
        ),
        (429, {"detail": "Tenant quota exceeded"}, {"Retry-After": "12"}, RateLimitError, "quota"),
        (500, None, {}, ServerError, "boom"),
    ],
)
def test_status_codes_map_to_typed_errors(mock, status, body, headers, exc, message) -> None:
    response = (
        httpx.Response(status, json=body, headers=headers)
        if body is not None
        else httpx.Response(status, text="boom")
    )
    mock.add("POST", "/v1/embeddings", response)
    with pytest.raises(exc) as info:
        client(mock, max_retries=0).embeddings.create(model="lfm2.5-350m", input="hi")
    assert message in str(info.value)
    assert info.value.status_code == status
    if status == 429:
        assert info.value.retry_after == 12.0


@pytest.mark.parametrize(
    "body",
    [
        {"status": "loading", "deployment": "nuextract3", "eta_seconds": 30.0, "message": "w"},
        {"detail": {"status": "loading", "deployment": "nuextract3", "eta_seconds": 30.0}},
    ],
)
def test_cold_model_202_raises_model_loading(mock: Recorder, body) -> None:
    mock.add("POST", "/v1/chat/completions", httpx.Response(202, json=body))
    with pytest.raises(ModelLoadingError) as info:
        client(mock).chat.completions.create(
            model="nuextract3", messages=[{"role": "user", "content": "hi"}]
        )
    assert info.value.deployment == "nuextract3"
    assert info.value.eta_seconds == 30.0


def test_idempotent_calls_retry_on_503_but_mutations_do_not(mock: Recorder) -> None:
    mock.add(
        "GET",
        "/v1/workflows/runs/run_1",
        httpx.Response(503, text="upstream down"),
        httpx.Response(200, json={"id": "run_1", "status": "running"}),
    )
    mock.add("POST", "/v1/workflows/intake/runs", httpx.Response(503, text="down"))
    c = client(mock)

    assert c.workflows.get_run("run_1").status == "running"
    assert len(mock.calls("GET", "/v1/workflows/runs/run_1")) == 2

    with pytest.raises(ServerError):
        c.workflows.run("intake", {"doc": "x"})
    assert len(mock.calls("POST", "/v1/workflows/intake/runs")) == 1


def test_retries_stop_after_max_retries(mock: Recorder) -> None:
    mock.add("POST", "/v1/rerank", httpx.Response(502, text="bad gateway"))
    with pytest.raises(ServerError):
        client(mock, max_retries=2).rerank(model="bge-reranker", query="q", documents=["a"])
    assert len(mock.calls("POST", "/v1/rerank")) == 3


def test_schema_save_conflict_updates_only_with_overwrite(mock: Recorder) -> None:
    spec = DynamicSchema(
        document_type="claim_form",
        fields=[DynamicField(name="policy_number", type="string")],
    )
    saved = {"name": "claim_form", "spec": spec.model_dump(exclude_none=True)}
    mock.add("POST", "/v1/studio/schemas/dynamic", httpx.Response(409, json={"detail": "exists"}))
    mock.add("PUT", "/v1/studio/schemas/dynamic/claim_form", httpx.Response(200, json=saved))
    c = client(mock)

    with pytest.raises(ConflictError):
        c.schemas.save(spec)
    assert c.schemas.save(spec, overwrite=True).name == "claim_form"
    put = mock.calls("PUT", "/v1/studio/schemas/dynamic/claim_form")[0]
    assert Recorder.body(put) == {
        "document_type": "claim_form",
        "fields": [{"name": "policy_number", "type": "string", "fields": []}],
    }


def test_async_client_extract_text_with_dynamic_schema(mock: Recorder) -> None:
    mock.add("POST", "/v1/extract/text", httpx.Response(200, json=EXTRACTION))

    async def go() -> str:
        async with AsyncClient(BASE, KEY, transport=httpx.MockTransport(mock)) as c:
            spec = {"document_type": "invoice", "fields": [{"name": "total", "type": "money"}]}
            result = await c.extract.text("Total 120.50 EUR", dynamic_schema=spec)
            return result.request_id

    assert asyncio.run(go()) == "req_1"
    body = Recorder.body(mock.requests[0])
    assert body["schema_mode"] == "dynamic"
    assert body["dynamic_schema"]["document_type"] == "invoice"
    assert mock.requests[0].headers["x-api-key"] == KEY


@pytest.mark.parametrize(
    "finished",
    [
        [{"run_id": "evt_1", "status": "Completed", "output": EXTRACTION, "error": None}],
        {"data": [{"run_id": "evt_1", "status": "Completed", "output": EXTRACTION}]},
    ],
)
def test_studio_extract_triggers_then_waits(mock: Recorder, finished) -> None:
    mock.add(
        "POST",
        "/v1/studio/extract",
        httpx.Response(200, json={"event_ids": ["evt_1"], "channel": "extract:ab",
                                  "topics": ["progress", "result"]}),
    )
    mock.add(
        "GET",
        "/v1/studio/runs/evt_1",
        httpx.Response(200, json={"data": [{"run_id": "evt_1", "status": "Running"}]}),
        httpx.Response(200, json=finished),
    )
    c = client(mock)
    spec = DynamicSchema(
        document_type="claim_form", fields=[DynamicField(name="policy_number", type="string")]
    )

    trigger = c.extract.studio(b"%PDF", filename="claim.pdf", dynamic_schema=spec,
                               deployment="nuextract3")
    run = c.extract.studio_wait(trigger.event_ids[0], poll_interval=0)

    assert run.status == "Completed"
    assert run.output["request_id"] == "req_1"
    body = Recorder.body(mock.requests[0])
    assert body["dynamic_schema"]["document_type"] == "claim_form"
    assert body["deployment"] == "nuextract3"
    assert body["filename"] == "claim.pdf"


def test_extraction_is_not_retried_on_gateway_timeout(mock: Recorder) -> None:
    mock.add("POST", "/v1/extract/text", httpx.Response(504, text="gateway timeout"))
    with pytest.raises(ServerError):
        client(mock).extract.text("Invoice INV-42")
    assert len(mock.calls("POST", "/v1/extract/text")) == 1


def test_extract_text_accepts_explicit_dynamic_schema_mode(mock: Recorder) -> None:
    mock.add("POST", "/v1/extract/text", httpx.Response(200, json=EXTRACTION))

    client(mock).extract.text("Invoice INV-42", schema_mode="dynamic")

    body = Recorder.body(mock.requests[0])
    assert body["schema_mode"] == "dynamic"
    assert "dynamic_schema" not in body


def test_flatten_recurses_into_objects_that_merely_contain_amount_and_currency() -> None:
    wrapped = {"value": "1", "confidence": 0.9}
    result = ExtractionResult.model_validate(
        {
            **EXTRACTION,
            "result": {
                "line": {
                    "amount": wrapped,
                    "currency": {"value": "EUR", "confidence": 0.8},
                    "tax": wrapped,
                },
                "total": EXTRACTION["result"]["total"],
            },
        }
    )

    assert result.flatten() == {
        "line": {"amount": "1", "currency": "EUR", "tax": "1"},
        "total": {"amount": "120.50", "currency": "EUR"},
    }


def test_embeddings_accept_base64_encoded_vectors(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/embeddings",
        httpx.Response(200, json={"data": [{"index": 0, "embedding": "AACAPw=="}]}),
    )

    out = client(mock).embeddings.create(model="lfm2.5-350m", input="hi", encoding_format="base64")

    assert out.data[0].embedding == "AACAPw=="
