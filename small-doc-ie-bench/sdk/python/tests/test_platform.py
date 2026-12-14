from __future__ import annotations

import httpx
from conftest import BASE, KEY, Recorder

from adbi_platform import Client, Workflow, WorkflowStep


def client(mock: Recorder) -> Client:
    return Client(BASE, KEY, transport=httpx.MockTransport(mock), retry_backoff=0)


def test_documents_parse_and_chunk(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/documents/parse",
        httpx.Response(200, json={"strategy": "pdf_text", "text": "Hello",
                                  "pages": [{"page": 1, "text": "Hello", "blocks": []}]}),
    )
    mock.add(
        "POST",
        "/v1/documents/chunk",
        httpx.Response(200, json={"chunks": [{"text": "Hello", "index": 0, "start": 0, "end": 5}],
                                  "stats": {"count": 1}}),
    )
    c = client(mock)

    parsed = c.documents.parse(b"%PDF", filename="a.pdf", strategy="pdf_text")
    chunks = c.documents.chunk(parsed.text, strategy="fixed", params={"size": 500})

    assert parsed.pages[0].text == "Hello"
    assert chunks.chunks[0].end == 5
    parse_body = Recorder.body(mock.requests[0])
    assert parse_body["strategy"] == "pdf_text"
    assert parse_body["filename"] == "a.pdf"
    assert Recorder.body(mock.requests[1]) == {
        "text": "Hello", "strategy": "fixed", "params": {"size": 500}
    }


def test_security_anonymize_roundtrip(mock: Recorder) -> None:
    mock.add(
        "POST",
        "/v1/security/anonymize",
        httpx.Response(200, json={"text": "Call <PERSON_1>", "token": "vault_abc",
                                  "entities": [{"type": "PERSON", "start": 5, "end": 15}]}),
    )
    mock.add("POST", "/v1/security/deanonymize",
             httpx.Response(200, json={"text": "Call Jane Doe"}))
    c = client(mock)

    anon = c.security.anonymize("Call Jane Doe", strategy="placeholder")
    restored = c.security.deanonymize(anon.text, token=anon.token or "")

    assert anon.entities[0].type == "PERSON"
    assert restored.text == "Call Jane Doe"
    assert Recorder.body(mock.requests[1]) == {"text": "Call <PERSON_1>", "token": "vault_abc"}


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
             httpx.Response(202, json={"id": "run_9", "workflow": "claims-intake",
                                       "status": "queued"}))
    mock.add(
        "GET",
        "/v1/workflows/runs/run_9",
        httpx.Response(200, json={"id": "run_9", "status": "running"}),
        httpx.Response(200, json={"id": "run_9", "status": "succeeded",
                                  "steps": [{"id": "parse", "status": "succeeded"}]}),
    )
    c = client(mock)

    assert c.workflows.save(spec).version == 2
    run = c.workflows.run("claims-intake", {"document_url": "s3://in/claim.pdf"})
    done = c.workflows.wait(run.id, poll_interval=0)

    assert run.status == "queued"
    assert done.status == "succeeded"
    assert done.steps[0].id == "parse"
    assert Recorder.body(mock.calls("POST", "/v1/workflows/claims-intake/runs")[0]) == {
        "input": {"document_url": "s3://in/claim.pdf"}
    }


def test_schedules_and_list_shapes(mock: Recorder) -> None:
    mock.add("POST", "/v1/workflows/schedules",
             httpx.Response(201, json={"id": "sch_1", "workflow": "claims-intake",
                                       "cron": "0 6 * * *", "timezone": "Europe/Paris"}))
    mock.add("GET", "/v1/workflows",
             httpx.Response(200, json={"workflows": [{"name": "claims-intake", "steps": []}]}))
    c = client(mock)

    sched = c.workflows.schedules.create("claims-intake", cron="0 6 * * *",
                                         timezone="Europe/Paris")
    listed = c.workflows.list()

    assert sched.id == "sch_1"
    assert [w.name for w in listed] == ["claims-intake"]
    assert Recorder.body(mock.requests[0])["enabled"] is True
