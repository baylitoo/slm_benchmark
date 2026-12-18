"""Architecture → family registry: pre-flight support detection.

The maintained mapping that replaces try-and-see onboarding. A model's
architecture (read from GGUF header metadata or ``config.json``, see
``hf_hub.inspect_repo``) resolves to a serving *family* — the contract that
tells the runtime how to serve it. This is NOT ``models.yaml`` (deployment
routing); it is the "do we support this architecture, and with which family"
question, answered from the repo's files without downloading the weights.

Granularity of the verdict:
  * ``supported``   — the architecture maps to a family; deploy now.
  * ``needs_family``— the architecture is detected but has no family contract
                      yet (a small PR to add one; whether llama.cpp can serve
                      it is verified at deploy, a separate runtime gate).
  * ``unsupported`` — nothing servable here (e.g. a non-GGUF, non-encoder repo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Architecture (lowercase, as reported by GGUF `general.architecture` or a
# config's `model_type`) -> family name. Multimodal archs map to a vision
# family; the extraction-vs-OCR nuance among vision families is a user choice
# (both are offered), so this is a sensible DEFAULT, never a lock-in.
ARCH_TO_FAMILY: dict[str, str] = {
    # text chat / extraction
    "llama": "openai_chat",
    "qwen2": "openai_chat",
    "qwen2moe": "openai_chat",
    "qwen3": "openai_chat",
    "qwen3moe": "openai_chat",
    # Qwen3.5 backbone: TEXT by default. NuExtract3 shares this exact arch but
    # needs a different serving contract (template via chat_template_kwargs) — it
    # is disambiguated BY NAME in resolve_family, not by arch. A generic Qwen3.5
    # text model lands here (openai_chat); a generic Qwen3.5-VL gets upgraded to
    # a vision family by the mmproj signal below.
    "qwen35": "openai_chat",
    "mistral": "openai_chat",
    "mixtral": "openai_chat",
    "gemma": "openai_chat",
    "gemma2": "openai_chat",
    "gemma3": "openai_chat",
    "phi2": "openai_chat",
    "phi3": "openai_chat",
    "stablelm": "openai_chat",
    "lfm2": "lfm2",
    # XHToken Spark-X2.5 (1.7B): a hybrid sliding-window/full-attention
    # backbone (ggml-org/llama.cpp#27868, merged 2026-09-06) -- own family
    # (not lumped into "openai_chat") purely so the KV-cache sizing engine
    # (serving.resources) can price its real, much cheaper per-token cost
    # instead of the generic dense-attention ceiling, same reason "lfm2" is
    # its own family and not just "openai_chat" underneath.
    "spark2_5": "spark2_5",
    # LiquidAI LFM3 (ggml-org/llama.cpp#31252). Every variant's GGUF reports
    # "lfm3" -- text, VL, Audio and Omni alike -- so modality comes from the
    # projector and the repo's tags, not the arch string.
    "lfm3": "lfm3",
    # vision (need an mmproj projector)
    "qwen2vl": "lfm2_vl",
    "qwen2_vl": "lfm2_vl",
    "qwen2.5vl": "lfm2_vl",
    "qwen3vl": "lfm2_vl",
    "qwen3_vl": "lfm2_vl",
    "lfm2-vl": "lfm2_vl",
    "lfm2_vl": "lfm2_vl",
    # OCR vision. Unlimited-OCR IS the DeepSeek-OCR architecture (SAM-ViT-B +
    # CLIP-L/14 vision tower → projector → DeepSeek-V2 MoE decoder). Its GGUF
    # `general.architecture` is "unlimited-ocr" (llama.cpp mtmd support merged
    # in ggml-org/llama.cpp#24969, 2026-06-24 — needs a llama-server built
    # after that). The deepseek-ocr lineage may report "deepseek-ocr" /
    # "deepseek2-ocr"; all map to the free-text OCR family.
    "unlimited-ocr": "vision_ocr",
    "deepseek-ocr": "vision_ocr",
    "deepseek2-ocr": "vision_ocr",
    # embeddings
    "gemma-embedding2": "embedding",
    "bert": "embedding",
    "nomic-bert": "embedding",
    "xlm-roberta": "embedding",
    "roberta": "embedding",
}

# Non-exhaustive vision archs (used only to sanity-flag a vision/mmproj mismatch).
VISION_ARCHS = frozenset(
    {
        "qwen2vl",
        "qwen2_vl",
        "qwen2.5vl",
        "qwen3vl",
        "qwen3_vl",
        "lfm2-vl",
        "lfm2_vl",
        "unlimited-ocr",
        "deepseek-ocr",
        "deepseek2-ocr",
    }
)

# Families that are multimodal — a repo whose family resolves to one of these
# is already vision, no upgrade needed.
VISION_FAMILIES = frozenset({"lfm2_vl", "lfm3_vl", "nuextract3", "vision_ocr", "decision_vl"})

# When a repo ships an mmproj it is MULTIMODAL regardless of the reported base
# LM architecture: llama.cpp reports the backbone (e.g. "lfm2" for LFM2-VL,
# "qwen2" for a Qwen2-VL). The projector is a stronger modality signal than the
# arch string, so a text-family suggestion is upgraded to a vision family —
# per-backbone when known, else a sensible default (vision extraction; the user
# can switch to vision_ocr for OCR).
TEXT_ARCH_TO_VISION_FAMILY: dict[str, str] = {
    "lfm2": "lfm2_vl",
    "lfm3": "lfm3_vl",
    "qwen2": "lfm2_vl",
    "qwen3": "lfm2_vl",
    "qwen35": "lfm2_vl",  # generic Qwen3.5-VL (a NuExtract3 is caught by name first)
    "llama": "lfm2_vl",
}
DEFAULT_VISION_FAMILY = "lfm2_vl"

# Archs whose SERVING support landed in llama.cpp only recently: the family
# contract exists, but the node's llama-server must be new enough to load the
# arch. This is a SEPARATE gate from "we have a family" — surfaced as a note so
# a "supported" verdict is honest ("rebuild the serving image if it won't
# load"). Keyed by arch → the note shown to the operator.
RUNTIME_NOTES: dict[str, str] = {
    "spark2_5": (
        "serving needs a llama-server built after ggml-org/llama.cpp#27868 "
        "(merged 2026-09-06, Spark-X2.5 support) — rebuild the serving image "
        "if the deploy fails to load. The published GGUF was converted with "
        "the model author's own llama.cpp fork; verify it loads against "
        "mainline before relying on it in production."
    ),
    "unlimited-ocr": (
        "serving needs a llama-server built after ggml-org/llama.cpp#24969 "
        "(2026-06-24) — rebuild the serving image if the deploy fails to load"
    ),
    "deepseek-ocr": (
        "serving needs a recent llama-server (deepseek-ocr mtmd support) — "
        "rebuild the serving image if the deploy fails to load"
    ),
    "deepseek2-ocr": (
        "serving needs a recent llama-server (deepseek-ocr mtmd support) — "
        "rebuild the serving image if the deploy fails to load"
    ),
    "qwen35": (
        "serving needs a llama-server built after ggml-org/llama.cpp#19468 "
        "(2026-02-10, Qwen3.5 dense/MoE + vision) — rebuild the serving image "
        "if the deploy fails to load. A vision deploy also needs an mmproj "
        "converted from THIS SAME checkpoint — a projector from a different "
        "Qwen3.5 size/variant has a mismatched output dimension and will not "
        "load (e.g. the 27B variant projects to 5120 dims, 35B-A3B to 2048)."
    ),
    "lfm3": (
        "serving needs a llama-server built after ggml-org/llama.cpp#31252 "
        "(merged 2026-10-27, LFM3-1.7B + LFM3-VL-2B) — rebuild the serving "
        "image if the deploy fails to load. LFM3-Omni-2B additionally needs "
        "ggml-org/llama.cpp#31257 (same day)."
    ),
}


# The LAST-RESORT transformers/AutoModel families (arch-agnostic: served from
# the repo's own chat template, no per-model contract). `transformers` is the
# safe default; `transformers_trust_remote_code` is the opt-in for custom-code
# checkpoints (config.json auto_map) that execute repo Python on the node.
TRANSFORMERS_FAMILY = "transformers"

# The memory disclaimer surfaced on any transformers verdict — carried on the
# verdict's ``runtime_note`` so the UI renders it in the SAME amber caveat as a
# runtime gate. States the preferred path plainly (the whole point of making
# this a last resort).
TRANSFORMERS_MEMORY_NOTE = (
    "served via transformers (AutoModel) — unquantized weights use ~2-3x the "
    "RAM of a GGUF Q4 and CPU inference is slower. Prefer a GGUF repo of this "
    "model if one exists; deploy here only as a last resort."
)


@dataclass(frozen=True)
class SupportVerdict:
    """The outcome of resolving an architecture to a family."""

    verdict: str  # "supported" | "needs_family" | "unsupported"
    family: str | None
    reason: str
    # A caveat about RUNTIME (not family) support — e.g. "needs a recent
    # llama-server". None when the runtime support is long-standing.
    runtime_note: str | None = None
    # needs_family because the repo itself cannot be served (no projector, no
    # GGUF), not because the family is uncertain: choosing a family won't fix it.
    missing_artifact: bool = False


Confidence = Literal["confirmed", "guessed"]


@dataclass(frozen=True)
class RepoSignals:
    """Everything the name/tag-based heuristics below need, bundled so each
    one takes a single object instead of a growing parameter list.
    ``tags``/``pipeline_tag``/``base_model`` come straight off the Hub API
    payload hf_hub.py already fetches (search + inspect_repo) — curated Hub
    metadata, not something parsed out of the repo id string."""

    arch: str  # normalized: lowercase, stripped
    repo_id: str | None
    tags: tuple[str, ...] = ()
    pipeline_tag: str | None = None
    base_model: str | None = None
    library_name: str | None = None
    # From the GGUF header, when hf_hub read it (see read_gguf_decision_type).
    gguf_decision_type: str | None = None
    gguf_header_read: bool = False
    # config.json ``architectures`` (``DebertaV2ForSequenceClassification``):
    # the head, which ``arch`` (the model_type) does not carry.
    architectures: tuple[str, ...] = ()


def _is_gliformer(signals: RepoSignals) -> bool:
    """A GLiFormer repo, by how it describes itself rather than by its backbone."""
    if (signals.library_name or "").strip().lower() == "gliformer":
        return True
    if any(str(tag).strip().lower() == "gliformer" for tag in signals.tags or ()):
        return True
    return "gliformer" in (signals.repo_id or "").lower()


def _is_vela(signals: RepoSignals, *, has_gguf: bool) -> bool:
    """A vllm-sr Vela package (vela3_encoder.py + UltraBERT custom code)."""
    if has_gguf:
        return False
    tag_set = {str(t).strip().lower() for t in signals.tags or ()}
    return "vela" in tag_set and bool(tag_set & {"system-one", DECISION_HUB_TAG})


def _audio_only(signals: RepoSignals) -> bool:
    """A projector repo tagged for audio with no image signal (LFM3-Audio-2B):
    its mmproj is an audio encoder, so a vision upgrade would be wrong."""
    tag_set = {str(t).strip().lower() for t in signals.tags or ()}
    if "audio" not in tag_set:
        return False
    return not ({"vision", "image-text-to-text"} & tag_set) and signals.pipeline_tag not in {
        "image-text-to-text",
        "image-to-text",
    }


# Text archs whose audio projector GENERATES speech (llama-server
# /v1/audio/speech). LFM3-Audio's GGUF reports plain "lfm3", so the audio
# signal comes from the repo (see _audio_only), not the arch.
SPEECH_ARCHS = frozenset({"lfm3"})


# Speech-to-text archs llama-server serves on /v1/audio/transcriptions
# (GGUF + audio mmproj).
TRANSCRIPTION_ARCHS = frozenset({"cohere_asr_v2"})
TRANSCRIPTION_RUNTIME_NOTE = "needs a llama-server build with llama.cpp #34034 (v1.2.0 or later)"


def _transcription_verdict(
    architecture: str | None, *, has_gguf: bool, has_mmproj: bool
) -> SupportVerdict:
    if not has_gguf:
        return SupportVerdict(
            "unsupported",
            None,
            f"speech-to-text architecture {architecture!r} is served by llama-server from a "
            "GGUF and its audio mmproj; pick a GGUF repo of this model "
            "(e.g. ggml-org/cohere-transcribe-2.0-nano-GGUF)",
        )
    if not has_mmproj:
        return SupportVerdict(
            "needs_family",
            "transcription",
            f"speech-to-text architecture {architecture!r} needs its audio encoder (mmproj), "
            "but this repo ships none — pick a repo that includes one",
            runtime_note=TRANSCRIPTION_RUNTIME_NOTE,
            missing_artifact=True,
        )
    return SupportVerdict(
        "supported",
        "transcription",
        f"architecture {architecture!r} with an audio mmproj → transcription "
        "(llama-server /v1/audio/transcriptions)",
        runtime_note=TRANSCRIPTION_RUNTIME_NOTE,
    )


# Encoder backbones as GGUF `general.architecture` or config `model_type`.
ENCODER_ARCHS = frozenset(
    {
        "bert",
        "modern-bert",
        "modernbert",
        "nomic-bert",
        "roberta",
        "xlm-roberta",
        "deberta",
        "deberta-v2",
        "distilbert",
        "electra",
    }
)
CLASSIFICATION_PIPELINES = frozenset({"text-classification", "zero-shot-classification"})
DECISION_HUB_TAG = "decision-model"

DECISION_RUNTIME_NOTE = (
    "served on /v1/systemone; needs a llama-server built after "
    "ggml-org/llama.cpp#29818 (merged 2026-10-02), and lfm3-d1 models "
    "(LiquidAI/d1-2B) need llama.cpp v1.0.0. Store deploys default to "
    "--ubatch-size 4096, since some (laya, clef, lfm2-d1-omni) evaluate the "
    "whole prompt in one batch."
)


def _text_classifier_backend(signals: RepoSignals, *, has_gguf: bool) -> str | None:
    """``gliclass`` / ``classifier`` for a safetensors text classifier the encoder
    server can load (Prompt Guard 2, ProtectAI's prompt-injection DeBERTa,
    GLiClass), else None.

    A fixed-head classifier needs the ``*ForSequenceClassification`` head in
    config.json, or an encoder backbone tagged ``text-classification``. GGUF
    repos stay with the decision path (llama.cpp serves those), and cross-encoder
    rerankers, which carry the same head, keep their family.
    """
    if has_gguf or signals.gguf_decision_type:
        return None
    tag_set = {str(t).strip().lower() for t in signals.tags or ()}
    if DECISION_HUB_TAG in tag_set:
        return None
    if (
        "gliclass" in signals.arch
        or (signals.library_name or "").strip().lower() == "gliclass"
        or any(a.lower().startswith("gliclass") for a in signals.architectures)
    ):
        return "gliclass"
    if _reranker_confidence(signals) is not None or _multi_vector_confidence(signals):
        return None
    has_head = any(a.endswith("ForSequenceClassification") for a in signals.architectures)
    # NLI checkpoints (*-xnli, *-mnli) carry the same head but score any label
    # set; the Hub marks them zero-shot-classification.
    if signals.pipeline_tag == "zero-shot-classification" and (
        has_head or signals.arch in ENCODER_ARCHS
    ):
        return "nli"
    if has_head:
        return "classifier"
    if signals.arch in ENCODER_ARCHS and signals.pipeline_tag == "text-classification":
        return "classifier"
    return None


TEXT_CLASSIFIER_FAMILIES = {
    "classifier": "encoder_classifier",
    "gliclass": "encoder_gliclass",
    "nli": "encoder_nli",
}


def _decision_confidence(signals: RepoSignals) -> Confidence | None:
    """Native decision models (llama.cpp #29818) share their backbone with
    embedding encoders (``modern-bert``) or chat models (``qwen35``), so the
    arch cannot tell them apart.

    * ``"confirmed"`` -- the GGUF header carries ``{arch}.decision.type``, the
      key llama-server itself switches on.
    * ``None`` -- the header was read and has no such key. The
      ``decision-model`` Hub tag is not trusted over it: most repos carrying
      the tag are chat fine-tunes that answer in text.
    * ``"guessed"`` -- header unread, and either the tag or an encoder
      backbone with a classification task. Needs the operator's confirmation.
    """
    if signals.gguf_decision_type:
        return "confirmed"
    if signals.gguf_header_read:
        return None
    tag_set = {str(t).strip().lower() for t in signals.tags or ()}
    if DECISION_HUB_TAG in tag_set:
        return "guessed"
    if (
        signals.arch in ENCODER_ARCHS
        and signals.pipeline_tag in CLASSIFICATION_PIPELINES
        # Older cross-encoders are tagged text-classification too.
        and _reranker_confidence(signals) is None
        and _multi_vector_confidence(signals) is None
    ):
        return "guessed"
    return None


def _decision_verdict(
    confidence: Confidence,
    *,
    architecture: str | None,
    decision_type: str | None,
    has_gguf: bool,
    has_mmproj: bool,
) -> SupportVerdict:
    family = "decision_vl" if has_mmproj else "decision"
    if confidence == "confirmed":
        return SupportVerdict(
            "supported",
            family,
            f"decision model ({decision_type!r} head on a {architecture!r} backbone) "
            f"→ {family} (/v1/systemone)",
            runtime_note=DECISION_RUNTIME_NOTE,
        )
    if not has_gguf:
        return SupportVerdict(
            "needs_family",
            family,
            f"possible decision model ({architecture!r} backbone) without a GGUF: "
            "decision models are served by llama-server, which needs a GGUF with "
            "decision metadata (ggml-org publishes them as ggml-org/<name>-GGUF). "
            "A model that answers in text needs a chat family instead.",
            runtime_note=DECISION_RUNTIME_NOTE,
            missing_artifact=True,
        )
    return SupportVerdict(
        "needs_family",
        family,
        f"possible decision model ({architecture!r} backbone): /v1/systemone "
        "answers only when the GGUF carries decision metadata, which could not be "
        "checked; confirm the family before deploying",
        runtime_note=DECISION_RUNTIME_NOTE,
    )


def _multi_vector_confidence(signals: RepoSignals) -> Confidence | None:
    """Multi-vector / late-interaction retrievers (ColBERT, PyLate) — one
    embedding vector PER TOKEN, scored query-vs-document with MaxSim, versus a
    dense embedding model's single pooled vector. Same backbone archs as
    embedding models (``modernbert``/``bert``), so arch can't tell them apart;
    and — the trap — the Hub tags them ``pipeline_tag: "sentence-similarity"``
    exactly like plain dense embedding models, so pipeline_tag can't either.
    Verified live against mixedbread-ai/mxbai-edge-colbert-v0-32m: pipeline_tag
    "sentence-similarity", library_name "PyLate", tags include "ColBERT" and
    "multi-vector".

    * ``"confirmed"`` — ``library_name == "PyLate"`` (the late-interaction
      training framework these checkpoints ship in — the strongest signal),
      or an explicit ``"colbert"`` / ``"multi-vector"`` / ``"pylate"`` /
      ``"late-interaction"`` Hub tag.
    * ``"guessed"`` — only the repo id contains ``"colbert"``. Fragile
      fallback; needs the operator's confirmation.
    """
    if signals.library_name and signals.library_name.lower() == "pylate":
        return "confirmed"
    tag_set = {t.lower() for t in signals.tags}
    if tag_set & {"colbert", "multi-vector", "pylate", "late-interaction"}:
        return "confirmed"
    if signals.repo_id and "colbert" in signals.repo_id.lower():
        return "guessed"
    return None


def _reranker_confidence(signals: RepoSignals) -> Confidence | None:
    """Cross-encoder rerankers are repurposed backbones — a BERT cross-encoder
    reports arch ``bert`` (identical to the embedding family). The arch alone
    can't disambiguate, so this leans on Hub-curated signals first, with the
    repo id string as a last-resort, LOW-confidence fallback. (Late-interaction
    / ColBERT signals are handled by ``_multi_vector_confidence``, which runs
    first in ``resolve_family`` — that's a different serving contract even
    when it happens to ship as a GGUF.)

    * ``"confirmed"`` — ``pipeline_tag == "text-ranking"`` (HF's own
      reranker/cross-encoder task tag — not ``"sentence-similarity"``, which
      embedding models also use and would false-positive here) or an
      explicit ``"reranker"``/``"cross-encoder"`` tag.
    * ``"guessed"`` — none of the above, but the repo id contains one of
      those keywords. Kept as a fallback (some repos carry no task
      metadata at all), but too fragile to auto-``"supported"`` on its own:
      a false positive (the keyword inside an unrelated compound word) or a
      false negative (a renamed derivative with no keyword) are both live
      risks for a bare substring match.
    """
    if signals.pipeline_tag == "text-ranking":
        return "confirmed"
    tag_set = {t.lower() for t in signals.tags}
    if tag_set & {"reranker", "cross-encoder"}:
        return "confirmed"
    if signals.repo_id and any(
        kw in signals.repo_id.lower() for kw in ("rerank", "cross-encoder", "crossencoder")
    ):
        return "guessed"
    return None


def _nuextract3_confidence(signals: RepoSignals) -> Confidence | None:
    """NuExtract3 shares the qwen3.5-VL backbone (arch ``qwen35``) with generic
    Qwen3.5 text/VL models but needs a DIFFERENT serving contract (the
    extraction template rides ``chat_template_kwargs``, not
    ``response_format``). Restricted to that backbone either way:

    * ``"confirmed"`` — ``cardData.base_model`` traces lineage back to a
      NuExtract release. Hub-recorded finetune/quantization provenance,
      survives a rename that would defeat a repo-id substring check.
    * ``"guessed"`` — only the repo id contains ``"nuextract"``. Fragile
      fallback for repos with no ``base_model`` recorded.
    """
    if signals.arch != "qwen35":
        return None
    if signals.base_model and "nuextract" in signals.base_model.lower():
        return "confirmed"
    if signals.repo_id and "nuextract" in signals.repo_id.lower():
        return "guessed"
    return None


def resolve_family(
    architecture: str | None,
    *,
    has_gguf: bool,
    has_safetensors: bool,
    has_mmproj: bool,
    repo_id: str | None = None,
    tags: tuple[str, ...] = (),
    pipeline_tag: str | None = None,
    base_model: str | None = None,
    library_name: str | None = None,
    gguf_decision_type: str | None = None,
    gguf_header_read: bool = False,
    architectures: tuple[str, ...] = (),
) -> SupportVerdict:
    """Map a detected architecture (+ repo shape) to a family and a verdict.

    The GGUF/llama.cpp path is always preferred. Only when the repo ships NO
    servable GGUF (safetensors-only) does the LAST-RESORT transformers family
    apply — the "no servable GGUF" hard gate (see ``_transformers_verdict``).

    ``repo_id``/``tags``/``pipeline_tag``/``base_model``/``library_name``
    disambiguate archs shared by models with different serving contracts
    (NuExtract3 vs a generic Qwen3.5-VL, both ``qwen35``; a ColBERT retriever
    or cross-encoder reranker vs a plain chat/embedding model on the same
    backbone) — see ``RepoSignals`` and the ``_*_confidence`` helpers.
    """
    arch = architecture.strip().lower() if architecture else ""
    runtime_note = RUNTIME_NOTES.get(arch)
    signals = RepoSignals(
        arch=arch,
        repo_id=repo_id,
        tags=tags,
        pipeline_tag=pipeline_tag,
        base_model=base_model,
        library_name=library_name,
        gguf_decision_type=gguf_decision_type,
        gguf_header_read=gguf_header_read,
        architectures=tuple(architectures),
    )

    # EmbeddingGemma 2 has optional media towers upstream, but our embeddings
    # API serves text only. Resolve before missing-arch, vision and generic
    # transformers fallbacks, including GGUF repos identified by Hub lineage.
    if (
        arch in {
            "embedding_gemma2", "embedding_gemma2_text", "embeddinggemma2model",
            "gemma-embedding2",
        }
        or (base_model or "").strip().lower() == "google/embeddinggemma-2"
        or (repo_id or "").strip().lower()
        in {"google/embeddinggemma-2", "ggml-org/embeddinggemma-2-gguf"}
    ):
        if has_gguf:
            return SupportVerdict(
                "supported", "embedding",
                "EmbeddingGemma 2 GGUF → text embeddings (llama-server, mean pooling)",
            )
        if has_safetensors:
            return SupportVerdict(
                "supported", "embeddinggemma2",
                "EmbeddingGemma 2 snapshot → text embeddings (SentenceTransformer)",
            )
        return SupportVerdict(
            "unsupported", None,
            "EmbeddingGemma 2 repo contains neither GGUF nor safetensors weights",
        )

    # Before the mmproj → vision upgrade and the transformers last resort: the
    # projector here is an audio encoder, and the safetensors checkpoint needs a
    # transformers release none of our runtimes ship.
    if arch in TRANSCRIPTION_ARCHS:
        return _transcription_verdict(architecture, has_gguf=has_gguf, has_mmproj=has_mmproj)

    # Encoder analyzers are detected by the gliner marker, not a base arch
    # (GLiNER2's base is mdeberta but that is NOT what we serve it as). These
    # ARE safetensors-only, so this must precede the transformers gate below.
    if "gliner" in arch:
        family = "encoder_gliner2" if "2" in arch else "encoder_gliner"
        return SupportVerdict("supported", family, f"analyzer architecture {architecture!r}")

    # GLiFormer ships no config.json at all (its weights are described by
    # gliner_config.json), so `arch` is empty and the "no architecture" gate
    # below would claim it. It is identified the way the repo advertises
    # itself: library_name, the gliformer tag, or the repo id. Note the repo
    # also carries a "gliner" TAG — matched on `arch` above, never on tags, so
    # the two families do not collide.
    if _is_gliformer(signals):
        return SupportVerdict(
            "supported", "encoder_gliformer", "GLiFormer analyzer (library_name=gliformer)"
        )

    # Vela packages carry the decision-model tag but no GGUF: the decision
    # branch below would call them unservable. Never "supported": serving one
    # executes the repo's Python, so the operator confirms the family.
    # Supported, not needs_family: the inspector's remote-code blocker (the
    # repo's config.json has auto_map) is the explicit approval step.
    if _is_vela(signals, has_gguf=has_gguf):
        return SupportVerdict(
            "supported",
            "encoder_vela",
            "Vela decision encoder → encoder_vela (/v1/systemone: choice, yes/no and "
            "spans). Loading it runs the repo's own Python on the serving node "
            "(trust_remote_code); approve it only if you trust that code.",
        )

    # Text classifiers share encoder backbones with decision models and, for
    # GLiClass, would otherwise fall to the transformers last resort. Both are
    # served by the encoder runtime.
    classifier_backend = _text_classifier_backend(signals, has_gguf=has_gguf)
    if classifier_backend is not None:
        classifier_family = TEXT_CLASSIFIER_FAMILIES[classifier_backend]
        return SupportVerdict(
            "supported",
            classifier_family,
            f"text classifier ({architecture!r}) → {classifier_family} (encoder runtime, "
            f"--backend {classifier_backend})",
        )

    # Decision models before every arch-based branch: Kev and lev report
    # "qwen35" and would otherwise resolve to a chat family, Laya and Julia-1
    # report "modern-bert" like an embedding encoder.
    decision_confidence = _decision_confidence(signals)
    if decision_confidence is not None:
        return _decision_verdict(
            decision_confidence,
            architecture=architecture,
            decision_type=gguf_decision_type,
            has_gguf=has_gguf,
            has_mmproj=has_mmproj,
        )

    if not architecture:
        if has_gguf:
            # A GGUF with no readable arch is still deployable as a plain chat
            # model — the family default the seed form already offers.
            return SupportVerdict(
                "needs_family",
                "openai_chat",
                "no architecture metadata found; defaulting to a plain chat family — "
                "confirm the family before deploying",
            )
        if has_safetensors:
            # No GGUF, no arch, but weights present — the transformers last
            # resort can still serve it from the repo's own chat template.
            return _transformers_verdict(architecture=None, has_mmproj=has_mmproj)
        return SupportVerdict(
            "unsupported",
            None,
            "no GGUF and no readable architecture — not a servable repo",
        )

    # NuExtract3 and reranker are both caught by Hub-metadata/name signals
    # before the has_gguf gate below — both are llama-server-only capabilities
    # (the qwen3.5-VL chat_template_kwargs extraction contract / the
    # --reranking pooling mode) with no transformers-runtime equivalent, so a
    # no-GGUF repo of either must not silently fall through into the generic
    # "transformers last resort" chat verdict below, which would misrepresent
    # what the repo actually is (e.g. a ColBERT late-interaction retriever
    # served as if it were a plain chat model). A "guessed" (name-only, low
    # confidence) match never auto-"supported"s regardless of GGUF/mmproj —
    # it always needs the operator's confirmation.
    nuextract3_confidence = _nuextract3_confidence(signals)
    if nuextract3_confidence == "guessed":
        return SupportVerdict(
            "needs_family",
            "nuextract3",
            f"repo id contains \"nuextract\" ({architecture!r} backbone) — a "
            "low-confidence guess from the name alone (no base_model lineage "
            "confirms it); confirm the family before deploying",
        )
    if nuextract3_confidence == "confirmed":
        if not has_gguf:
            return SupportVerdict(
                "needs_family",
                "nuextract3",
                f"base_model lineage indicates NuExtract3 ({architecture!r} backbone), "
                "but no GGUF is present — NuExtract3 is served via llama-server and "
                "needs a GGUF file; find a GGUF repo of this model.",
                missing_artifact=True,
            )
        if not has_mmproj:
            return SupportVerdict(
                "needs_family",
                "nuextract3",
                "NuExtract3 needs a vision projector but this repo ships no mmproj — "
                "pick a repo that includes one",
                runtime_note=runtime_note,
                missing_artifact=True,
            )
        return SupportVerdict(
            "supported", "nuextract3", f"NuExtract3 ({architecture!r} extraction contract)"
        )

    # Multi-vector / late-interaction (ColBERT, PyLate) — one task that ships in
    # two incompatible artifact shapes, so it resolves to two different families
    # by what the repo actually contains: a GGUF is served by llama-server
    # --reranking (family ``reranker``, e.g. LFM2.5-ColBERT-350M-GGUF); a
    # safetensors-only checkpoint (e.g. mixedbread-ai/mxbai-edge-colbert-v0-32m)
    # by the multi-vector runtime (family ``multi_vector``). Both answer on
    # /v1/rerank. Checked BEFORE the cross-encoder reranker branch below since
    # its signals are more specific.
    multi_vector_confidence = _multi_vector_confidence(signals)
    reranker_confidence = _reranker_confidence(signals)
    # A name-only ColBERT guess must not outrank a CONFIRMED cross-encoder
    # signal (e.g. LFM2.5-ColBERT-350M-GGUF carries pipeline_tag "text-ranking"):
    # the confirmed Hub metadata wins, so fall through to the reranker branch.
    if multi_vector_confidence == "guessed" and reranker_confidence != "confirmed":
        return SupportVerdict(
            "needs_family",
            "multi_vector" if not has_gguf and has_safetensors else "reranker",
            f"repo id suggests a ColBERT / late-interaction retriever ({architecture!r} "
            "backbone) — a low-confidence guess from the name alone (no library_name/"
            "tags confirm it); confirm the family before deploying",
        )
    if multi_vector_confidence == "confirmed":
        if has_gguf:
            return SupportVerdict(
                "supported",
                "reranker",
                f"Hub metadata indicates a ColBERT / late-interaction retriever "
                f"({architecture!r} backbone) with a GGUF → reranker (llama-server "
                "--reranking)",
                runtime_note=runtime_note,
            )
        if has_safetensors:
            return SupportVerdict(
                "supported",
                "multi_vector",
                f"Hub metadata indicates a ColBERT / late-interaction retriever "
                f"({architecture!r} backbone), safetensors-only → multi_vector "
                "(sentence-transformers MultiVectorEncoder, MaxSim scoring)",
            )
        return SupportVerdict(
            "unsupported",
            None,
            f"Hub metadata indicates a ColBERT / late-interaction retriever "
            f"({architecture!r} backbone) but the repo ships neither a GGUF nor "
            "safetensors weights — nothing servable here",
        )

    if reranker_confidence == "guessed":
        return SupportVerdict(
            "needs_family",
            "reranker",
            f"repo id suggests a reranker/cross-encoder ({architecture!r} backbone) — "
            "a low-confidence guess from the name alone (no pipeline_tag/tags confirm "
            "it); confirm the family before deploying",
        )
    if reranker_confidence == "confirmed":
        if not has_gguf:
            # A cross-encoder without a GGUF: llama-server --reranking needs one,
            # and a safetensors cross-encoder runtime (sentence-transformers
            # CrossEncoder) is not wired up yet — honest needs_family, not a
            # silent fall-through to the generic transformers chat verdict.
            return SupportVerdict(
                "needs_family",
                "reranker",
                f"Hub metadata indicates a reranker/cross-encoder ({architecture!r} "
                "backbone), but no GGUF is present — reranking is served via "
                "llama-server's --reranking mode and needs a GGUF file; find a GGUF "
                "repo of this model.",
                missing_artifact=True,
            )
        return SupportVerdict(
            "supported",
            "reranker",
            f"Hub metadata indicates a reranker/cross-encoder ({architecture!r} "
            "backbone) → reranker",
            runtime_note=runtime_note,
        )

    # No servable GGUF in THIS repo: even a llama.cpp-supported arch cannot be
    # served here via llama-server (it needs a .gguf file). If weights are
    # present, redirect to the transformers last resort (with the memory note
    # nudging the operator to a GGUF repo); otherwise it is not servable here.
    if not has_gguf:
        if has_safetensors:
            return _transformers_verdict(architecture=arch, has_mmproj=has_mmproj)
        return SupportVerdict(
            "unsupported",
            None,
            f"architecture {architecture!r} detected but the repo ships neither a "
            "GGUF nor safetensors weights — nothing servable here",
        )

    family = ARCH_TO_FAMILY.get(arch)
    if family is not None:
        # A projector means multimodal even when the arch reports a text
        # backbone (LFM2-VL → "lfm2", Qwen2-VL → "qwen2"): upgrade to a vision
        # family so the deploy gets --mmproj + the right response contract.
        if has_mmproj and family not in VISION_FAMILIES:
            if _audio_only(signals) and arch in SPEECH_ARCHS:
                return SupportVerdict(
                    "supported",
                    "speech",
                    f"architecture {architecture!r} with an audio projector → speech "
                    "(llama-server /v1/audio/speech)",
                    runtime_note=runtime_note,
                )
            if _audio_only(signals):
                return SupportVerdict(
                    "unsupported",
                    None,
                    f"architecture {architecture!r} with an audio projector — "
                    "audio input has no serving path here",
                    runtime_note=runtime_note,
                )
            vision_family = TEXT_ARCH_TO_VISION_FAMILY.get(arch, DEFAULT_VISION_FAMILY)
            return SupportVerdict(
                "supported",
                vision_family,
                f"architecture {architecture!r} with an mmproj projector → "
                f"{vision_family} (vision) — switch to vision_ocr for OCR",
                runtime_note=runtime_note,
            )
        # Sanity: a vision-arch family with no projector will fail at load.
        if arch in VISION_ARCHS and not has_mmproj:
            return SupportVerdict(
                "needs_family",
                family,
                f"vision architecture {architecture!r} but the repo ships no mmproj "
                "projector — pick a repo that includes one",
                runtime_note=runtime_note,
                missing_artifact=True,
            )
        return SupportVerdict(
            "supported",
            family,
            f"architecture {architecture!r} → {family}",
            runtime_note=runtime_note,
        )

    # Unknown arch but a projector present → still multimodal; suggest a vision
    # family rather than a blank needs_family.
    if has_mmproj:
        return SupportVerdict(
            "needs_family",
            DEFAULT_VISION_FAMILY,
            f"architecture {architecture!r} is not recognized but the repo ships an "
            "mmproj projector — try a vision family",
        )
    return SupportVerdict(
        "needs_family",
        None,
        f"architecture {architecture!r} is not recognized — pick a family manually "
        "before deploying",
    )


def _transformers_verdict(*, architecture: str | None, has_mmproj: bool) -> SupportVerdict:
    """The last-resort transformers verdict for a safetensors-only repo.

    ``supported`` — we CAN serve it — but the memory disclaimer rides
    ``runtime_note`` so the preferred (GGUF) path is stated loudly at the
    decision point. Custom-code detection (config.json ``auto_map``) is a
    deploy-time concern; the operator picks ``transformers_trust_remote_code``
    explicitly when the load needs it.
    """
    arch_label = f"architecture {architecture!r}" if architecture else "no readable architecture"
    return SupportVerdict(
        "supported",
        TRANSFORMERS_FAMILY,
        f"{arch_label}: no GGUF in this repo — {TRANSFORMERS_FAMILY} (last resort)",
        runtime_note=TRANSFORMERS_MEMORY_NOTE,
    )
