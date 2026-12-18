"""Document-type classification: label sets, page text, and three classifier backends.

Every backend answers the same question -- a score per candidate label for one
text -- so the API and the splitter never know which one ran:

* ``rules``   keyword/regex baseline, no model needed (EN + FR keywords).
* ``encoder`` zero-shot classification by a deployed GLiNER2 encoder through
  the encoder server's ``tasks`` schema on ``/chat/completions``.
* ``chat``    an SLM prompted for a constrained JSON answer.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from docie_bench.llm.model_profiles import ModelProfile
from docie_bench.llm.response_format import build_response_format, is_generic_style

BackendName = Literal["rules", "encoder", "chat"]

# A model reads one page or the head of a document, never a whole bundle.
MAX_MODEL_CHARS = 4000
MAX_PAGES = 300
PAGE_CONCURRENCY = 4


class LabelSpec(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=400)
    keywords: list[str] = Field(default_factory=list, max_length=50)


class LabelScore(BaseModel):
    label: str
    score: float


@dataclass(frozen=True)
class _Preset:
    description: str
    keywords: tuple[str, ...]


# Strong title words count double in the rules backend (see _TITLE_WEIGHT).
PRESETS: dict[str, _Preset] = {
    "invoice": _Preset(
        "A bill requesting payment for goods or services, with totals and tax.",
        ("invoice", "facture", "tax invoice", "invoice number", "numero de facture",
         "amount due", "montant du", "total ttc", "total ht", "tva", "vat", "due date",
         "date d'echeance", "bill to", "facture n"),
    ),
    "purchase order": _Preset(
        "A buyer's order to a supplier listing items, quantities and agreed prices.",
        ("purchase order", "bon de commande", "po number", "order number", "numero de commande",
         "ship to", "requested by", "buyer", "acheteur", "commande n"),
    ),
    "delivery note": _Preset(
        "A document accompanying a shipment listing delivered items, without prices.",
        ("delivery note", "bon de livraison", "packing slip", "delivered", "livre le",
         "date de livraison", "delivery date", "shipped", "carrier", "transporteur",
         "received by", "recu par", "bl n"),
    ),
    "receipt": _Preset(
        "Proof of a payment already made, typically from a shop or terminal.",
        ("receipt", "recu", "ticket de caisse", "paid", "paye", "payment received",
         "change", "rendu", "cash", "especes", "card payment", "paiement cb",
         "merci de votre visite", "thank you for your purchase"),
    ),
    "contract": _Preset(
        "An agreement between parties setting out obligations, terms and signatures.",
        ("contract", "contrat", "agreement", "accord", "terms and conditions", "the parties",
         "les parties", "hereinafter", "ci-apres", "article 1", "signature", "governing law",
         "en foi de quoi", "witness whereof"),
    ),
    "id document": _Preset(
        "An identity document such as a passport, ID card or residence permit.",
        ("passport", "passeport", "identity card", "carte d'identite", "carte nationale",
         "date of birth", "date de naissance", "nationality", "nationalite", "place of birth",
         "lieu de naissance", "expiry date", "date d'expiration", "residence permit",
         "titre de sejour"),
    ),
    "payslip": _Preset(
        "A salary statement showing gross pay, deductions and net pay for a period.",
        ("payslip", "pay slip", "bulletin de paie", "bulletin de salaire", "fiche de paie",
         "gross pay", "salaire brut", "net pay", "net a payer", "cotisations", "employer",
         "employeur", "pay period", "periode de paie", "salaire de base"),
    ),
    "bank statement": _Preset(
        "A bank's statement of account movements and balances over a period.",
        ("bank statement", "releve de compte", "releve bancaire", "account statement",
         "opening balance", "solde initial", "closing balance", "solde final", "iban", "bic",
         "debit", "credit", "nouveau solde", "ancien solde"),
    ),
    "cv": _Preset(
        "A resume describing a person's experience, education and skills.",
        ("curriculum vitae", "resume", "cv", "work experience", "experience professionnelle",
         "education", "formation", "skills", "competences", "languages", "langues",
         "professional experience", "references", "centres d'interet"),
    ),
    "other": _Preset("Anything that is none of the other types.", ()),
}

_PRESET_DISPLAY = {
    "invoice": "invoice",
    "purchase order": "purchase order",
    "delivery note": "delivery note",
    "receipt": "receipt",
    "contract": "contract",
    "id document": "ID document",
    "payslip": "payslip",
    "bank statement": "bank statement",
    "cv": "CV",
    "other": "other",
}

DEFAULT_PRESET = "business-documents"


def preset_labels() -> list[LabelSpec]:
    """The built-in label set: common business document types."""
    return [
        LabelSpec(name=_PRESET_DISPLAY[key], description=p.description, keywords=list(p.keywords))
        for key, p in PRESETS.items()
    ]


def is_other(label: str) -> bool:
    return normalize(label) in {"other", "autre", "unknown"}


# --- page text -------------------------------------------------------------------


@dataclass
class DocumentText:
    pages: list[str]
    source: str
    notes: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def joined(self) -> str:
        return "\n\n".join(p for p in self.pages if p.strip())


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def extract_page_texts(path: Path) -> DocumentText:
    """One text per page, in order. PDFs read their text layer; pages without
    one are OCR'd by the same liteparse backend the parse path uses."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return DocumentText([path.read_text(encoding="utf-8", errors="replace")], "text")
    if suffix in IMAGE_SUFFIXES:
        from docie_bench.ocr.factory import get_ocr_backend

        blocks = get_ocr_backend("tesseract").extract(path)
        return DocumentText(["\n".join(b.text for b in blocks)], "ocr")
    if suffix != ".pdf":
        raise ValueError(
            f"unsupported file type {path.suffix or '<none>'}; send a PDF, image or text"
        )

    import pdf_inspector

    from docie_bench.ocr.pdf_text import PdfTextBackend

    page_count = int(pdf_inspector.classify_pdf(str(path)).page_count)
    if page_count > MAX_PAGES:
        raise TooManyPagesError(f"{page_count} pages; the limit is {MAX_PAGES}")
    by_page: dict[int, list[str]] = {}
    for block in PdfTextBackend().extract(path):
        by_page.setdefault(block.page, []).append(block.text)
    page_count = max([page_count, *by_page]) if by_page else page_count
    pages = ["\n".join(by_page.get(n, [])) for n in range(1, page_count + 1)]
    empty = [str(n) for n, text in enumerate(pages, start=1) if not text.strip()]
    notes = []
    if empty:
        notes.append(
            f"No text found on page(s) {', '.join(empty)} even after OCR; "
            "they are attached to the preceding document when splitting."
        )
    return DocumentText(pages, "pdf_text", notes)


# --- backends --------------------------------------------------------------------


class Classifier(Protocol):
    name: str

    async def score(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        """A score in [0, 1] for every label, highest first."""
        ...


class TooManyPagesError(ValueError):
    """The document is longer than one request may read."""


class ClassifierError(Exception):
    """The backing model could not produce a usable classification."""


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    return "".join(c for c in folded if not unicodedata.combining(c)).lower()


def _ranked(labels: Sequence[LabelSpec], scores: dict[str, float]) -> list[LabelScore]:
    out = [
        LabelScore(label=spec.name, score=round(scores.get(spec.name, 0.0), 4))
        for spec in labels
    ]
    out.sort(key=lambda item: item.score, reverse=True)
    return out


_TITLE_WEIGHT = 3.0
_STOPWORDS = {
    "a", "an", "the", "of", "or", "and", "le", "la", "les", "de", "des", "du", "un", "une"
}


def _keywords_for(spec: LabelSpec) -> list[str]:
    preset = PRESETS.get(normalize(spec.name))
    words = [*spec.keywords, *(preset.keywords if preset else ())]
    if not words:
        words = [spec.name]
        if spec.description:
            words += [
                w for w in re.findall(r"[\w']{4,}", normalize(spec.description))
                if w not in _STOPWORDS
            ]
    return list(dict.fromkeys(normalize(w) for w in words if w.strip()))


class RulesClassifier:
    """Keyword baseline: counts label keywords, with title-line hits weighted up."""

    name = "rules"

    async def score(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        return self.score_sync(text, labels, multi_label=multi_label)

    def score_sync(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        body = normalize(text)
        head = "\n".join(body.splitlines()[:6])
        raw: dict[str, float] = {}
        for spec in labels:
            if is_other(spec.name):
                continue
            hits = 0.0
            for word in _keywords_for(spec):
                pattern = r"(?<!\w)" + re.escape(word) + r"(?!\w)"
                count = len(re.findall(pattern, body))
                if count:
                    hits += min(count, 3) + (_TITLE_WEIGHT if re.search(pattern, head) else 0.0)
            raw[spec.name] = hits
        others = [spec.name for spec in labels if is_other(spec.name)]
        total = sum(raw.values())
        if multi_label:
            scores = {name: 1.0 - math.exp(-hits / 3.0) for name, hits in raw.items()}
            for name in others:
                scores[name] = 1.0 if total == 0 else 0.0
            return _ranked(labels, scores)
        if total == 0:
            return _ranked(labels, dict.fromkeys(others[:1], 1.0))
        # Softmax over hits: a clear winner scores high, a tie stays ambiguous.
        top = max(raw.values())
        exp = {name: math.exp((hits - top) / 2.0) for name, hits in raw.items()}
        norm = sum(exp.values())
        return _ranked(labels, {name: value / norm for name, value in exp.items()})


def _headers(profile: ModelProfile) -> dict[str, str]:
    return {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"}


async def _post(
    client: httpx.AsyncClient, profile: ModelProfile, body: dict[str, Any]
) -> dict[str, Any]:
    url = f"{profile.base_url.rstrip('/')}/chat/completions"
    try:
        response = await client.post(
            url, json=body, headers=_headers(profile), timeout=profile.timeout_seconds
        )
    except httpx.HTTPError as exc:
        raise ClassifierError(f"{profile.model} is unreachable: {exc}") from exc
    if response.status_code >= 400:
        raise ClassifierError(
            f"{profile.model} answered {response.status_code}: {response.text[:300]}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ClassifierError(f"{profile.model} returned a non-JSON response") from exc
    if not isinstance(payload, dict):
        raise ClassifierError(f"{profile.model} returned an unexpected payload")
    return payload


def _content_json(completion: dict[str, Any]) -> Any:
    try:
        return json.loads(completion["choices"][0]["message"]["content"])
    except (LookupError, TypeError, ValueError) as exc:
        raise ClassifierError("model response carries no parseable JSON content") from exc


_ENCODER_TASK = "document_type"


@dataclass
class EncoderClassifier:
    """Zero-shot classification by an encoder deployment.

    Sends both the GLiNER2 ``tasks`` schema (``classify_text``) and ``labels``,
    which zero-shot classifiers (GLiClass, NLI) score instead; their answer is
    ``classification`` rows, GLiNER2's is a label, a list of labels, or
    ``{label, confidence}`` rows.
    """

    profile: ModelProfile
    client: httpx.AsyncClient
    name: str = "encoder"

    async def score(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        names = [spec.name for spec in labels]
        completion = await _post(
            self.client,
            self.profile,
            {
                "model": self.profile.model,
                "messages": [{"role": "user", "content": text[:MAX_MODEL_CHARS]}],
                "tasks": {_ENCODER_TASK: {"labels": names, "multi_label": multi_label}},
                "labels": names,
            },
        )
        payload = completion.get("docie_encoder")
        if not isinstance(payload, dict):
            payload = _content_json(completion)
        rows_scored = payload.get("classification") if isinstance(payload, dict) else None
        if isinstance(rows_scored, list):
            return _ranked(labels, _scores_by_name(names, rows_scored, key="score"))
        moderation = payload.get("moderation") if isinstance(payload, dict) else None
        if not isinstance(moderation, dict) or _ENCODER_TASK not in moderation:
            raise ClassifierError(
                "encoder response has no classification; serve a GLiNER2 checkpoint"
            )
        answer = moderation[_ENCODER_TASK]
        rows = answer if isinstance(answer, list) else [answer]
        return _ranked(labels, _scores_by_name(names, rows, key="confidence"))


def _scores_by_name(names: Sequence[str], rows: Sequence[Any], *, key: str) -> dict[str, float]:
    """Encoder answer rows (a bare label or ``{label, <key>}``) keyed by the
    requested label they name, scores clamped to [0, 1]."""
    by_folded = {normalize(name): name for name in names}
    scores: dict[str, float] = {}
    for row in rows:
        label, score = (
            (row.get("label"), row.get(key, 1.0)) if isinstance(row, dict) else (row, 1.0)
        )
        name = by_folded.get(normalize(str(label or "")))
        if name is None:
            continue
        try:
            scores[name] = min(max(float(score), 0.0), 1.0)
        except (TypeError, ValueError):
            scores[name] = 1.0
    return scores


_SCHEMA_ENFORCING_STYLES = {"openai_json_schema", "llamacpp_schema"}

_CHAT_SYSTEM = (
    "You classify business documents. Read the document and pick the matching "
    "type(s) from the allowed labels only. Answer in the JSON schema given."
)


@dataclass
class ChatClassifier:
    """SLM classification with a constrained JSON answer; scores are self-reported."""

    profile: ModelProfile
    client: httpx.AsyncClient
    name: str = "chat"
    max_tokens: int = 256

    async def score(
        self, text: str, labels: Sequence[LabelSpec], *, multi_label: bool
    ) -> list[LabelScore]:
        names = [spec.name for spec in labels]
        item = {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": names},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["label", "confidence"],
            "additionalProperties": False,
        }
        schema: dict[str, Any] = (
            {
                "type": "object",
                "properties": {"labels": {"type": "array", "items": item}},
                "required": ["labels"],
                "additionalProperties": False,
            }
            if multi_label
            else item
        )
        options = "\n".join(
            f"- {spec.name}: {spec.description}" if spec.description else f"- {spec.name}"
            for spec in labels
        )
        task = (
            "List every label that applies, each with a confidence."
            if multi_label
            else "Pick the single best label and your confidence."
        )
        # Honor the profile's format (e.g. json_object where json_schema returns
        # empty content); purpose-built styles fall back to plain json_schema.
        declared = self.profile.response_format_style
        style = declared if is_generic_style(declared) else "openai_json_schema"
        response_format, extra = build_response_format(style, "classification", schema)
        if style not in _SCHEMA_ENFORCING_STYLES:
            task += f"\nAnswer with JSON matching this schema: {json.dumps(schema)}"
        prompt = (
            f"Allowed labels:\n{options}\n\n{task}\n\n"
            f"Document:\n<<<\n{text[:MAX_MODEL_CHARS]}\n>>>"
        )
        body: dict[str, Any] = {
            "model": self.profile.model,
            "messages": [
                {"role": "system", "content": _CHAT_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            **extra,
        }
        if response_format is not None:
            body["response_format"] = response_format
        completion = await _post(self.client, self.profile, body)
        parsed = _content_json(completion)
        rows = parsed.get("labels") if multi_label and isinstance(parsed, dict) else [parsed]
        if not isinstance(rows, list):
            raise ClassifierError("model answer has no labels")
        allowed = set(names)
        scores: dict[str, float] = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("label") not in allowed:
                continue
            try:
                confidence = min(max(float(row.get("confidence", 1.0)), 0.0), 1.0)
            except (TypeError, ValueError):
                confidence = 1.0
            scores[str(row["label"])] = confidence
        if not scores and not multi_label:
            raise ClassifierError("model answered with no allowed label")
        if not multi_label:
            # The rest share what the model did not claim, never more than its
            # pick: a low-confidence answer must not flip the prediction.
            (picked, confidence), = scores.items()
            rest = [n for n in names if n != picked]
            for n in rest:
                scores[n] = min((1.0 - confidence) / len(rest), confidence)
            ranked = _ranked(labels, scores)
            ranked.sort(key=lambda item: item.label != picked)
            return ranked
        return _ranked(labels, scores)


async def score_pages(
    classifier: Classifier,
    pages: Sequence[str],
    labels: Sequence[LabelSpec],
    *,
    multi_label: bool,
) -> list[list[LabelScore] | None]:
    """Scores per page (``None`` for a page with no text), bounded concurrency."""
    gate = asyncio.Semaphore(PAGE_CONCURRENCY)

    async def one(text: str) -> list[LabelScore] | None:
        if not text.strip():
            return None
        async with gate:
            return await classifier.score(text, labels, multi_label=multi_label)

    return list(await asyncio.gather(*(one(text) for text in pages)))
