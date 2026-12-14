from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docie_bench.agents import pii
from docie_bench.platform.security import vault
from docie_bench.platform.security.anonymization import (
    OperatorConfig,
    anonymize_text,
    restore,
)
from docie_bench.settings import get_settings
from docie_bench.storage.db import dispose_engine, init_engine

TEXT = "Contact jane.doe@acme.fr or +33 6 12 34 56 78. Again: jane.doe@acme.fr"


@dataclass(frozen=True)
class _Span:
    type: str
    start: int
    end: int


@pytest.fixture
def encryption_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "test-encryption-key")
    monkeypatch.setenv("ANONYMIZE_HASH_SALT", "tenant-salt")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def no_encryption_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _run(op: str, **params: object) -> str:
    return anonymize_text(
        TEXT, tenant_id="acme", default_operator=OperatorConfig(op=op, **params)
    ).text


def test_placeholder_is_stable_per_value() -> None:
    assert _run("placeholder") == "Contact [EMAIL_1] or [PHONE_1]. Again: [EMAIL_1]"


def test_mask_keeps_last_chars_and_separators() -> None:
    masked = _run("mask", keep_last=2)
    assert "+** * ** ** ** 78" in masked
    assert "jane" not in masked


def test_redact_removes_values() -> None:
    assert _run("redact") == "Contact  or . Again: "


def test_hash_is_salted_per_tenant_and_stable(encryption_key: None) -> None:
    first = anonymize_text(TEXT, tenant_id="acme", default_operator=OperatorConfig(op="hash"))
    other = anonymize_text(TEXT, tenant_id="globex", default_operator=OperatorConfig(op="hash"))
    email_hash = first.items[0].replacement
    assert len(email_hash) == 12
    assert first.items[2].replacement == email_hash
    assert other.items[0].replacement != email_hash


def test_pseudonymize_is_realistic_deterministic_and_unique(encryption_key: None) -> None:
    text = (
        "Alice Martin met Bob Stone in Paris; card 4111 1111 1111 1111, "
        "IBAN FR14 2004 1010 0505 0001 3M02 606."
    )
    pseudo = OperatorConfig(op="pseudonymize")

    def detector(value: str, *, entity_types: list[str] | None) -> Sequence[_Span]:
        spans = [_Span("PERSON", 0, 12), _Span("PERSON", 17, 26), _Span("LOCATION", 30, 35)]
        return [*spans, *pii.analyze(value, entity_types)]

    one = anonymize_text(text, tenant_id="acme", default_operator=pseudo, detector=detector)
    two = anonymize_text(text, tenant_id="acme", default_operator=pseudo, detector=detector)
    assert one.text == two.text
    replaced = {item.type: item.replacement for item in one.items}
    assert {"PERSON", "LOCATION", "CREDIT_CARD", "IBAN"} <= set(replaced)
    assert len(set(one.mapping)) == len(one.items)  # one token per distinct value
    card_digits = "".join(c for c in replaced["CREDIT_CARD"] if c.isdigit())
    assert pii._luhn_ok(card_digits)
    assert card_digits != "4111111111111111"
    assert pii._iban_ok(replaced["IBAN"])
    assert replaced["IBAN"].startswith("FR")
    assert restore(one.text, one.mapping)[0] == text


def test_empty_entity_types_detects_nothing() -> None:
    assert anonymize_text(TEXT, tenant_id="acme", entity_types=[]).text == TEXT


def test_restore_matches_word_tokens_as_whole_words() -> None:
    assert restore("York and New Yorker", {"York": "Leeds"}) == ("Leeds and New Yorker", 1)


def test_placeholder_skips_tokens_already_in_source() -> None:
    result = anonymize_text("[EMAIL_1] jane@acme.fr", tenant_id="acme")
    assert result.text == "[EMAIL_1] [EMAIL_2]"
    assert restore(result.text, result.mapping)[0] == "[EMAIL_1] jane@acme.fr"


@pytest.mark.parametrize("op", ["hash", "pseudonymize"])
def test_word_adjacent_spans_round_trip(encryption_key: None, op: str) -> None:
    text = "Call+33 6 12 34 56 78now"
    result = anonymize_text(text, tenant_id="acme", default_operator=OperatorConfig(op=op))
    assert result.items
    assert restore(result.text, result.mapping) == (text, 1)


def test_restore_is_single_pass() -> None:
    # A restored value that looks like another token must not be re-replaced.
    text, count = restore("[A_1] and [A_10]", {"[A_1]": "[A_10]", "[A_10]": "x"})
    assert (text, count) == ("[A_10] and x", 2)


def test_vault_round_trip_and_expiry(encryption_key: None, tmp_path: Path) -> None:
    init_engine(f"sqlite:///{tmp_path / 'vault.db'}")
    try:
        clock = [1_000.0]
        mapping = {"[EMAIL_1]": "a@b.fr"}
        token, expires = vault.store_mapping(
            mapping, tenant_id="acme", ttl_seconds=60, now=lambda: clock[0]
        )
        assert expires == 1_060.0
        assert vault.load_mapping(token, tenant_id="acme", now=lambda: clock[0]) == mapping
        assert vault.load_mapping(token, tenant_id="globex", now=lambda: clock[0]) is None
        clock[0] = 1_061.0
        assert vault.load_mapping(token, tenant_id="acme", now=lambda: clock[0]) is None
    finally:
        dispose_engine()


def test_vault_in_memory_without_database(encryption_key: None) -> None:
    mapping = {"[PHONE_1]": "06 12 34 56 78"}
    token, _ = vault.store_mapping(mapping, tenant_id="acme", now=lambda: 0.0)
    assert vault.load_mapping(token, tenant_id="acme", now=lambda: 10.0) == mapping
    assert vault.load_mapping(token, tenant_id="acme", now=lambda: 10_000.0) is None


def test_api_anonymize_then_deanonymize_llm_output(encryption_key: None) -> None:
    from docie_bench.api import app

    client = TestClient(app)
    response = client.post(
        "/v1/security/anonymize",
        json={
            "text": TEXT,
            "operators": {"PHONE": {"op": "mask"}},
            "default_operator": "placeholder",
            "reversible": True,
            "ttl_seconds": 120,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"].startswith("Contact [EMAIL_1] or +** * ** **")
    assert [i["operator"] for i in body["items"]] == ["placeholder", "mask", "placeholder"]
    assert "jane.doe@acme.fr" not in response.text
    answer = "Sure, I will write to [EMAIL_1] today."
    restored = client.post(
        "/v1/security/deanonymize", json={"text": answer, "vault_token": body["vault_token"]}
    )
    assert restored.json() == {
        "text": "Sure, I will write to jane.doe@acme.fr today.",
        "restored": 1,
    }
    missing = client.post("/v1/security/deanonymize", json={"text": "x", "vault_token": "vlt_nope"})
    assert missing.status_code == 404


def test_api_restores_output_longer_than_the_input_limit(encryption_key: None) -> None:
    from docie_bench.api import app

    client = TestClient(app)
    text = " " * 199_994 + "a@b.fr"
    body = client.post("/v1/security/anonymize", json={"text": text, "reversible": True}).json()
    assert len(body["text"]) > 200_000
    restored = client.post(
        "/v1/security/deanonymize", json={"text": body["text"], "vault_token": body["vault_token"]}
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["text"] == text


def test_api_reversible_without_encryption_key_is_503(no_encryption_key: None) -> None:
    from docie_bench.api import app

    client = TestClient(app)
    response = client.post("/v1/security/anonymize", json={"text": TEXT, "reversible": True})
    assert response.status_code == 503
    plain = client.post("/v1/security/anonymize", json={"text": TEXT})
    assert plain.status_code == 200
    assert plain.json()["vault_token"] is None
