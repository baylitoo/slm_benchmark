"""NLI zero-shot classifiers (xnli / mnli) on the encoder runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from docie_bench.encoders.classification import NliBackend, classifier_kind_from_config
from docie_bench.encoders.server import create_encoder_app
from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.platform.documents.classification import EncoderClassifier, LabelSpec
from docie_bench.serving.arch_registry import resolve_family
from docie_bench.serving.catalog import available_backends
from docie_bench.serving.model_store import get_family

NLI_REPO = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
HEAD = ("DebertaV2ForSequenceClassification",)


class FakeZeroShot:
    """The transformers zero-shot pipeline's call shape."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        text: str,
        *,
        candidate_labels: list[str],
        multi_label: bool,
        hypothesis_template: str = "This example is {}.",
    ) -> Any:
        self.calls.append(
            {
                "text": text,
                "labels": candidate_labels,
                "multi_label": multi_label,
                "template": hypothesis_template,
            }
        )
        ranked = sorted(candidate_labels, key=lambda label: -self.scores.get(label, 0.0))
        return {
            "sequence": text,
            "labels": ranked,
            "scores": [self.scores.get(label, 0.0) for label in ranked],
        }


@pytest.mark.parametrize(
    ("pipeline_tag", "family"),
    [("zero-shot-classification", "encoder_nli"), ("text-classification", "encoder_classifier")],
)
def test_nli_repos_resolve_to_the_nli_family(pipeline_tag: str, family: str) -> None:
    verdict = resolve_family(
        "deberta-v2", has_gguf=False, has_safetensors=True, has_mmproj=False,
        repo_id=NLI_REPO, pipeline_tag=pipeline_tag, architectures=HEAD,
        tags=("transformers", "safetensors", "deberta-v2", pipeline_tag),
    )
    assert (verdict.verdict, verdict.family) == ("supported", family)


def test_nli_family_runs_on_the_encoder_with_its_backend() -> None:
    family = get_family("encoder_nli")
    assert (family.analyzer, family.encoder_backend) == (True, "nli")
    assert not family.trust_remote_code
    assert available_backends("encoder_nli") == ["encoder"]


def test_snapshot_with_an_entailment_head_is_served_as_nli(tmp_path: Path) -> None:
    config = {
        "architectures": list(HEAD),
        "id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert classifier_kind_from_config(str(tmp_path)) == "nli"
    config["id2label"] = {"0": "BENIGN", "1": "INJECTION"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert classifier_kind_from_config(str(tmp_path)) == "classifier"


def test_backend_scores_every_label_independently() -> None:
    pipe = FakeZeroShot({"facture": 0.91, "contrat": 0.12})
    backend = NliBackend(NLI_REPO, classifier=pipe)
    scores = backend.score_labels("Facture n° 42, total 120 €", ["contrat", "facture"], 0.5)
    assert scores == [{"label": "facture", "score": 0.91}, {"label": "contrat", "score": 0.12}]
    assert pipe.calls[0]["multi_label"] is True
    with pytest.raises(ValueError, match="labels"):
        backend.score_labels("x", None, 0.5)


async def test_classify_page_reads_zero_shot_scores() -> None:
    backend = NliBackend(NLI_REPO, classifier=FakeZeroShot({"invoice": 0.88, "receipt": 0.3}))
    app = create_encoder_app(model_id="nli", backend=backend)
    labels = [LabelSpec(name="invoice"), LabelSpec(name="receipt"), LabelSpec(name="contract")]
    profile = ModelProfile(name="nli", model="nli", base_url="http://serving/v1", api_key="k")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        scores = await EncoderClassifier(profile=profile, client=client).score(
            "Invoice 42", labels, multi_label=False
        )
    ranked = [(s.label, round(s.score, 2)) for s in scores]
    assert ranked[:2] == [("invoice", 0.88), ("receipt", 0.3)]


def _decide(backend: NliBackend, body: dict[str, Any]) -> httpx.Response:
    from fastapi.testclient import TestClient

    with TestClient(create_encoder_app(model_id="nli", backend=backend)) as client:
        return client.post("/v1/systemone", json=body)


def test_systemone_answers_choice_and_noul_by_entailment() -> None:
    pipe = FakeZeroShot(
        {
            "La phrase révèle une donnée de santé.": 0.9,
            "La phrase ne révèle aucune donnée sensible.": 0.1,
            "La personne est malade.": 0.8,
        }
    )
    questions = {
        "art9": {
            "type": "choice",
            "criteria": {
                "sante": "La phrase révèle une donnée de santé.",
                "aucune": "La phrase ne révèle aucune donnée sensible.",
            },
        },
        "malade": {"type": "noul", "instructions": "La personne est malade."},
        "note": {"type": "score"},
    }
    response = _decide(
        NliBackend(NLI_REPO, classifier=pipe),
        {"state": "Il suit une chimiothérapie.", "questions": questions},
    )
    assert response.status_code == 200
    answers = response.json()["answers"]
    assert answers["art9"]["choice"] == "sante"
    assert answers["art9"]["probabilities"] == pytest.approx({"sante": 0.9, "aucune": 0.1})
    assert answers["art9"]["confidence"] == pytest.approx(0.9)
    assert answers["malade"] == {"type": "noul", "noul": pytest.approx(0.8)}
    assert answers["note"]["error"] == "unsupported_type"
    # The description is the hypothesis itself, not wrapped in an English template.
    assert {call["template"] for call in pipe.calls} == {"{}"}


def test_systemone_needs_a_text_state() -> None:
    response = _decide(
        NliBackend(NLI_REPO, classifier=FakeZeroShot({})),
        {"state": None, "questions": {"q": {"type": "noul", "instructions": "x"}}},
    )
    assert response.status_code == 400


def test_long_templates_shrink_the_chunks_instead_of_truncating_them() -> None:
    pipe = FakeZeroShot({})
    backend = NliBackend(NLI_REPO, classifier=pipe)
    backend.input_window = 60
    backend.count_tokens = lambda text: len(text.split())  # type: ignore[method-assign]
    template = " ".join(["Selon le texte ci-dessus, il est établi que"] * 3) + " {}."
    question = {
        "type": "noul",
        "instructions": "la personne est malade",
        "hypothesis_template": template,
    }
    backend.system_one(" ".join(["mot"] * 200), {"q": question})
    pair = backend.count_tokens(template.format(question["instructions"])) + 2
    assert len(pipe.calls) > 1
    assert all(backend.count_tokens(call["text"]) + pair <= 60 for call in pipe.calls)
