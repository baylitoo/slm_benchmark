"""Text-classification backends for the encoder shim.

Two shapes share one method, ``score_labels(text, labels, threshold)``, which
returns ``[{"label": str, "score": float}, ...]`` sorted by score:

* :class:`SequenceClassificationBackend` — any HF
  ``AutoModelForSequenceClassification`` checkpoint with a fixed label head
  (Prompt Guard 2, ProtectAI's prompt-injection DeBERTa). Request labels are
  ignored; every head label is scored.
* :class:`GliclassBackend` — GLiClass zero-shot classifiers, which score the
  labels the caller sends.
* :class:`NliBackend` — NLI checkpoints (``*-xnli`` / ``*-mnli``) through the
  transformers zero-shot pipeline: each label is scored as the entailment of a
  hypothesis built from it.

Inputs longer than the model's window are scored chunk by chunk and each label
keeps its highest score, so a payload placed after token 512 is still read. On a
multi-chunk input the scores are therefore per-label maxima: they need not sum
to 1, and the top entry is not a verdict. Threshold the label you care about
(e.g. ``MALICIOUS``) instead of reading the first one.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from docie_bench.encoders.server import model_input_window, split_for_window

logger = logging.getLogger("docie_bench.encoders.classification")

DEFAULT_CLASSIFIER_WINDOW_TOKENS = 512
# [CLS]/[SEP] (or <s>/</s>) are added by the tokenizer on top of the text.
_SPECIAL_TOKENS_RESERVE = 2
# A premise/hypothesis pair adds a separator between them ([SEP] or </s></s>).
_PAIR_SPECIAL_TOKENS = 2


def _count_tokens_with(tokenizer: Any) -> Callable[[str], int]:
    def count(text: str) -> int:
        encode = getattr(tokenizer, "encode", None)
        if encode is not None:
            try:
                return len(encode(text, add_special_tokens=False))
            except Exception as exc:  # noqa: BLE001 - never fail a request on this
                logger.debug("tokenizer_count_failed", extra={"docie_error": str(exc)})
        return max(1, len(text) // 4)

    return count


def chunks_for_window(text: str, count_tokens: Callable[[str], int], budget: int) -> list[str]:
    """``split_for_window``, then halve any piece still over the budget.

    The line splitter cuts on whitespace only, so a whitespace-free span (a
    Chinese paragraph, a base64 blob) can come back larger than the window, and
    the pipeline's truncation would drop its tail unscored.
    """

    def fit(piece: str) -> list[str]:
        if len(piece) <= 1 or count_tokens(piece) <= budget:
            return [piece]
        middle = len(piece) // 2
        return [*fit(piece[:middle]), *fit(piece[middle:])]

    return [part for piece in split_for_window(text, count_tokens, budget) for part in fit(piece)]


def _flatten_scores(raw: Any) -> list[dict[str, Any]]:
    """A transformers pipeline answers ``[{...}]`` or ``[[{...}]]`` per input."""
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        return [item for item in raw[0] if isinstance(item, dict)]
    return [item for item in (raw or []) if isinstance(item, dict)]


def max_scores(per_chunk: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Fold chunk results: each label keeps its highest score, sorted desc."""
    best: dict[str, float] = {}
    for scores in per_chunk:
        for item in scores:
            label = str(item.get("label", ""))
            if not label:
                continue
            score = float(item.get("score", 0.0))
            if label not in best or score > best[label]:
                best[label] = score
    return [
        {"label": label, "score": score}
        for label, score in sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    ]


class SequenceClassificationBackend:
    """Fixed-head text classifier via ``transformers.pipeline``.

    ``classifier`` is an injection seam: any callable with the
    text-classification pipeline's call signature and ``model``/``tokenizer``
    attributes.
    """

    zero_shot = False

    def __init__(self, model_id: str, *, classifier: Any = None) -> None:
        self.model_id = model_id
        if classifier is None:
            try:
                from transformers import pipeline
            except ImportError as exc:  # pragma: no cover - environment-dependent
                raise RuntimeError(
                    "the sequence-classification encoder backend requires transformers "
                    "(shipped in the 'encoders' extra): pip install 'small-doc-ie-bench[encoders]'"
                ) from exc
            classifier = pipeline("text-classification", model=model_id, top_k=None)
        self._classifier = classifier
        window = model_input_window(getattr(classifier, "model", None)) or model_input_window(
            classifier
        )
        self.input_window = max(
            1, (window or DEFAULT_CLASSIFIER_WINDOW_TOKENS) - _SPECIAL_TOKENS_RESERVE
        )
        self.count_tokens = _count_tokens_with(getattr(classifier, "tokenizer", None))

    def score_labels(
        self, text: str, labels: list[str] | None, threshold: float
    ) -> list[dict[str, Any]]:
        del labels, threshold  # the head's labels are fixed; all are reported
        chunks = chunks_for_window(text, self.count_tokens, self.input_window)
        return max_scores(
            [
                _flatten_scores(self._classifier(chunk, top_k=None, truncation=True))
                for chunk in chunks
            ]
        )


class GliclassBackend:
    """GLiClass zero-shot classifier (lazy import of the ``gliclass`` package)."""

    zero_shot = True

    def __init__(self, model_id: str, *, classifier: Any = None) -> None:
        self.model_id = model_id
        if classifier is None:
            try:
                from gliclass import GLiClassModel, ZeroShotClassificationPipeline
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "GLiClass models need the 'gliclass' package, which is not part of "
                    "this install: pip install gliclass"
                ) from exc
            model = GLiClassModel.from_pretrained(model_id)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            classifier = ZeroShotClassificationPipeline(
                model, tokenizer, classification_type="multi-label", device="cpu"
            )
        self._classifier = classifier
        window = model_input_window(getattr(classifier, "model", None))
        self.input_window = max(
            1, (window or DEFAULT_CLASSIFIER_WINDOW_TOKENS) - _SPECIAL_TOKENS_RESERVE
        )
        self.count_tokens = _count_tokens_with(getattr(classifier, "tokenizer", None))

    def score_labels(
        self, text: str, labels: list[str] | None, threshold: float
    ) -> list[dict[str, Any]]:
        if not labels:
            raise ValueError("a zero-shot classifier needs 'labels' to score")
        # The labels are encoded alongside the text, so they share its window.
        label_cost = sum(self.count_tokens(label) + 1 for label in labels)
        budget = max(1, self.input_window - label_cost)
        chunks = chunks_for_window(text, self.count_tokens, budget)
        return max_scores(
            [
                _flatten_scores(self._classifier(chunk, labels, threshold=threshold))
                for chunk in chunks
            ]
        )


class NliBackend:
    """Zero-shot classification by an NLI model (lazy transformers import).

    Labels are scored independently (``multi_label``): each score is the
    entailment probability of ``hypothesis_template`` filled with the label.
    """

    zero_shot = True
    # The transformers zero-shot pipeline's own default, used by score_labels.
    LABEL_TEMPLATE = "This example is {}."

    def __init__(self, model_id: str, *, classifier: Any = None) -> None:
        self.model_id = model_id
        if classifier is None:
            try:
                from transformers import pipeline
            except ImportError as exc:  # pragma: no cover - environment-dependent
                raise RuntimeError(
                    "the NLI encoder backend requires transformers "
                    "(shipped in the 'encoders' extra): pip install 'small-doc-ie-bench[encoders]'"
                ) from exc
            classifier = pipeline("zero-shot-classification", model=model_id)
        self._classifier = classifier
        window = model_input_window(getattr(classifier, "model", None))
        self.input_window = max(
            1, (window or DEFAULT_CLASSIFIER_WINDOW_TOKENS) - _SPECIAL_TOKENS_RESERVE
        )
        self.count_tokens = _count_tokens_with(getattr(classifier, "tokenizer", None))

    def score_labels(
        self, text: str, labels: list[str] | None, threshold: float
    ) -> list[dict[str, Any]]:
        del threshold  # every label is reported; callers threshold
        if not labels:
            raise ValueError("a zero-shot classifier needs 'labels' to score")
        budget = self._premise_budget(labels, self.LABEL_TEMPLATE)
        per_chunk: list[list[dict[str, Any]]] = []
        for chunk in chunks_for_window(text, self.count_tokens, budget):
            raw = self._classifier(chunk, candidate_labels=labels, multi_label=True)
            result = raw[0] if isinstance(raw, list) else raw
            per_chunk.append(
                [
                    {"label": str(label), "score": float(score)}
                    for label, score in zip(
                        result.get("labels", []), result.get("scores", []), strict=False
                    )
                ]
            )
        return max_scores(per_chunk)

    def system_one(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        """``/v1/systemone`` by entailment: ``choice`` scores each option's
        description (or its key) as a hypothesis, ``noul`` scores the question's
        ``instructions`` sentence. Other types answer with an error."""
        if not isinstance(state, str) or not state.strip():
            raise ValueError("an NLI model needs a text 'state'")
        answers = {qid: self._answer(state, question) for qid, question in questions.items()}
        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {"input_tokens": self.count_tokens(state), "output_tokens": 0},
        }

    def _answer(self, state: str, question: Any) -> dict[str, Any]:
        if not isinstance(question, dict):
            return {"error": "invalid_question", "message": "a question must be an object"}
        qtype = question.get("type", "choice")
        template = str(question.get("hypothesis_template") or "{}")
        if qtype == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, dict) or len(criteria) < 2:
                return {"type": qtype, "error": "invalid_question",
                        "message": "a choice needs at least two criteria"}
            hypotheses = {str(key): str(desc or key) for key, desc in criteria.items()}
            entail = self._entailment(state, list(hypotheses.values()), template)
            raw = {key: entail.get(hyp, 0.0) for key, hyp in hypotheses.items()}
            total = sum(raw.values()) or 1.0
            probabilities = {key: score / total for key, score in raw.items()}
            choice = max(probabilities, key=lambda key: probabilities[key])
            return {
                "type": qtype,
                "choice": choice,
                "probabilities": probabilities,
                "confidence": probabilities[choice],
            }
        if qtype == "noul":
            hypothesis = str(question.get("instructions") or "").strip()
            if not hypothesis:
                return {"type": qtype, "error": "invalid_question",
                        "message": "a noul question needs 'instructions' (the statement to test)"}
            score = self._entailment(state, [hypothesis], template)[hypothesis]
            return {"type": qtype, "noul": score}
        return {"type": qtype, "error": "unsupported_type",
                "message": f"an NLI model answers choice and noul questions, not {qtype!r}"}

    def _premise_budget(self, hypotheses: list[str], template: str) -> int:
        """Tokens left for a state chunk once the longest hypothesis, as the
        model sees it (template applied), and the pair separators are paired
        with it, so the pipeline never truncates a chunk."""
        longest = max(self.count_tokens(template.format(h)) for h in hypotheses)
        return max(1, self.input_window - longest - _PAIR_SPECIAL_TOKENS)

    def _entailment(self, state: str, hypotheses: list[str], template: str) -> dict[str, float]:
        """Each hypothesis's entailment probability, max over the state's chunks."""
        budget = self._premise_budget(hypotheses, template)
        best: dict[str, float] = {}
        for chunk in chunks_for_window(state, self.count_tokens, budget):
            raw = self._classifier(
                chunk, candidate_labels=hypotheses, multi_label=True, hypothesis_template=template
            )
            result = raw[0] if isinstance(raw, list) else raw
            pairs = zip(result.get("labels", []), result.get("scores", []), strict=False)
            for label, score in pairs:
                best[str(label)] = max(best.get(str(label), 0.0), float(score))
        return best


def _is_nli_config(config: dict[str, Any]) -> bool:
    id2label = config.get("id2label")
    if not isinstance(id2label, dict):
        return False
    return any("entail" in str(label).lower() for label in id2label.values())


def classifier_kind_from_config(model_path: str) -> str | None:
    """``classifier``/``gliclass``/``nli`` when a local snapshot's config.json says so."""
    config_file = Path(model_path) / "config.json"
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    architectures = [str(a) for a in config.get("architectures") or []]
    model_type = str(config.get("model_type") or "").lower()
    if "gliclass" in model_type or any(a.lower().startswith("gliclass") for a in architectures):
        return "gliclass"
    if any(a.endswith("ForSequenceClassification") for a in architectures):
        # An entailment head answers any label set; a fixed head only its own.
        return "nli" if _is_nli_config(config) else "classifier"
    return None


def classifier_kind_from_id(model_id: str) -> str | None:
    lowered = model_id.lower()
    if "gliclass" in lowered:
        return "gliclass"
    if "prompt-guard" in lowered or "prompt-injection" in lowered:
        return "classifier"
    return None
