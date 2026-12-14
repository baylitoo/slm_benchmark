from __future__ import annotations

import httpx
import pytest
from conftest import BASE, KEY, Recorder

from adbi_platform import Client, ResponseValidationError, Workflow, WorkflowStep


def client(mock: Recorder) -> Client:
    return Client(BASE, KEY, transport=httpx.MockTransport(mock), retry_backoff=0)


def test_documents_parse_chunk_embed(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/documents/parse",
        httpx.Response(200, json={"strategy": "pdf_text", "page_count": 1, "text": "Hello",
                                  "pages": [{"page": 1, "text": "Hello", "markdown": "Hello",
                                             "blocks": [{"id": "b1", "text": "Hello",
                                                         "kind": "line"}]}],
                                  "latency_ms": 12, "cache_hit": False}),
    )
    mock.add(
        "POST",
        "/v1/documents/chunk",
        httpx.Response(200, json={"chunks": [{"id": "c0", "text": "Hello", "start": 0, "end": 5,
                                              "page": 1, "tokens_estimate": 2}],
                                  "stats": {"strategy": "fixed", "count": 1}}),
    )
    mock.add(
        "POST",
        "/v1/documents/embed",
        httpx.Response(200, json={"model": "embeddinggemma-300m", "modality": "text",
                                  "strategy": "chunks", "dimensions": 3, "latency_ms": 9,
                                  "items": [{"id": "c0", "source": {"kind": "chunk"},
                                             "vector": [0.1, 0.2, 0.3], "norm": 1.0}]}),
    )
    c = client(mock)

    parsed = c.documents.parse(b"%PDF", filename="a.pdf", strategy="pdf_text", pages="1-3",
                               formats=["text", "markdown"])
    chunks = c.documents.chunk(pages=parsed.pages, strategy="fixed", params={"size": 500})
    vectors = c.documents.embed(chunks=chunks.chunks, model="embeddinggemma-300m")

    assert parsed.pages[0].blocks[0].kind == "line"
    assert vectors.vectors == [[0.1, 0.2, 0.3]]
    parse_req = mock.requests[0]
    assert b'filename="a.pdf"' in parse_req.content
    assert b"text,markdown" in parse_req.content
    chunk_body = Recorder.body(mock.requests[1])
    assert chunk_body["pages"][0]["page"] == 1
    assert chunk_body["strategy"] == "fixed"
    embed_body = Recorder.body(mock.requests[2])
    assert embed_body["model"] == "embeddinggemma-300m"
    assert embed_body["chunks"][0]["id"] == "c0"


def test_security_detect_anonymize_roundtrip(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/security/pii/detect",
        httpx.Response(200, json={"results": [{"index": 0, "counts": {"PERSON": 1},
                                               "spans": [{"type": "PERSON", "start": 5,
                                                          "end": 13, "text": "Jane Doe",
                                                          "score": 0.93,
                                                          "analyzer": "gliner"}]}],
                                  "counts": {"PERSON": 1}, "analyzers": ["regex", "gliner"],
                                  "model": "gliner-multi-pii", "latency_ms": 40.0}),
    )
    mock.add(
        "POST",
        "/v1/security/anonymize",
        httpx.Response(200, json={"text": "Call <PERSON_1>", "vault_token": "vt_abc",
                                  "expires_at": 1.0,
                                  "items": [{"type": "PERSON", "start": 5, "end": 13,
                                             "operator": "placeholder",
                                             "replacement": "<PERSON_1>", "reversible": True}]}),
    )
    mock.add("POST", "/v1/security/deanonymize",
             httpx.Response(200, json={"text": "Call Jane Doe", "restored": 1}))
    c = client(mock)

    found = c.security.detect_pii("Call Jane Doe", model="gliner-multi-pii", min_score=0.5)
    anon = c.security.anonymize("Call Jane Doe", operators={"EMAIL": "mask"}, reversible=True)
    restored = c.security.deanonymize(anon.text, vault_token=anon.vault_token or "")

    assert found.spans[0].text == "Jane Doe"
    assert anon.items[0].replacement == "<PERSON_1>"
    assert restored.restored == 1
    assert Recorder.body(mock.requests[1]) == {
        "text": "Call Jane Doe",
        "default_operator": {"op": "placeholder"},
        "operators": {"EMAIL": {"op": "mask"}},
        "reversible": True,
    }
    assert Recorder.body(mock.requests[2]) == {"text": "Call <PERSON_1>", "vault_token": "vt_abc"}


def test_workflow_save_upserts_then_run_and_wait(mock: Recorder) -> None:
    spec = Workflow(
        name="claims-intake",
        steps=[
            WorkflowStep(id="parse", kind="parse", params={"strategy": "pdf_text"}),
            WorkflowStep(id="pii", kind="pii_detect", params={"text": "{{steps.parse.output}}"}),
        ],
    )
    mock.add("POST", "/v1/workflows", httpx.Response(409, json={"detail": "exists"}))
    mock.add("PUT", "/v1/workflows/claims-intake",
             httpx.Response(200, json={**spec.model_dump(), "version": 2}))
    mock.add("POST", "/v1/workflows/claims-intake/runs",
             httpx.Response(202, json={"run_id": "run_9", "status": "queued",
                                       "mode": "inngest"}))
    mock.add(
        "GET",
        "/v1/workflows/runs/run_9",
        httpx.Response(200, json={"id": "run_9", "status": "running"}),
        httpx.Response(200, json={"id": "run_9", "status": "succeeded",
                                  "steps": [{"id": "parse", "status": "succeeded"}]}),
    )
    c = client(mock)

    assert c.workflows.save(spec).version == 2
    started = c.workflows.run("claims-intake", {"document_url": "s3://in/claim.pdf"})
    done = c.workflows.wait(started.run_id, poll_interval=0)

    assert started.mode == "inngest"
    assert done.status == "succeeded"
    assert done.steps[0].id == "parse"
    assert set(Recorder.body(mock.calls("PUT", "/v1/workflows/claims-intake")[0])) == {
        "name", "description", "steps"
    }
    assert Recorder.body(mock.calls("POST", "/v1/workflows/claims-intake/runs")[0]) == {
        "input": {"document_url": "s3://in/claim.pdf"}
    }


def test_schedule_create_and_list_shapes(mock: Recorder) -> None:
    mock.add("POST", "/v1/workflows/schedules",
             httpx.Response(201, json={"id": "sch_1", "name": "claims-intake",
                                       "workflow": "claims-intake", "cron": "0 6 * * *",
                                       "timezone": "Europe/Paris", "enabled": True,
                                       "next_fire_at": "2026-12-15T06:00:00+01:00"}))
    mock.add("GET", "/v1/workflows",
             httpx.Response(200, json=[{"name": "claims-intake", "steps": [], "version": 1}]))
    mock.add("DELETE", "/v1/workflows/schedules/sch_1", httpx.Response(204))
    c = client(mock)

    sched = c.workflows.schedules.create("claims-intake", cron="0 6 * * *",
                                         timezone="Europe/Paris")
    listed = c.workflows.list()
    c.workflows.schedules.delete("sch_1")

    assert sched.next_fire_at is not None
    assert [w.name for w in listed] == ["claims-intake"]
    assert Recorder.body(mock.requests[0]) == {
        "name": "claims-intake", "workflow": "claims-intake", "cron": "0 6 * * *",
        "timezone": "Europe/Paris", "input": {}, "enabled": True,
    }


def test_unreadable_response_is_an_adbi_error(mock: Recorder) -> None:
    mock.add("GET", "/v1/workflows/runs/run_1", httpx.Response(200, json={"status": "running"}))
    with pytest.raises(ResponseValidationError) as info:
        client(mock).workflows.get_run("run_1")
    assert info.value.body == {"status": "running"}
