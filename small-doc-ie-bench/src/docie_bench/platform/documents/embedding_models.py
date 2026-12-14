"""Which deployed models can embed, and what they embed (text, images, document pages)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel

from docie_bench.serving.model_store import FAMILIES

Modality = Literal["text", "image", "document"]

# Page-image retrievers (ColPali / ColQwen / DSE / VisRAG class) and native
# document embedders: one vector set per rendered page.
_DOCUMENT_HINTS = re.compile(
    r"colpali|colqwen|colsmol|colflor|colnomic|visrag|dse-|vdr-|gme-|"
    r"jina-embeddings-v4|nomic-embed-multimodal",
    re.IGNORECASE,
)
# Joint image/text spaces (CLIP / SigLIP class).
_IMAGE_HINTS = re.compile(r"clip|siglip|nomic-embed-vision", re.IGNORECASE)


class EmbedModel(BaseModel):
    name: str
    store_name: str | None = None
    family: str | None = None
    runtime: str | None = None
    modality: Modality
    state: str | None = None
    ready: bool = False


def classify_modality(name: str, family: str | None, source: str | None = None) -> Modality:
    """Modality from the family contract first, then the model's name/source; unknown => text."""
    hint = " ".join(part for part in (name, source or "") if part)
    if _DOCUMENT_HINTS.search(hint):
        return "document"
    contract = FAMILIES.get(family or "")
    if (contract is not None and contract.vision) or _IMAGE_HINTS.search(hint):
        return "image"
    return "text"


def _is_embedder(runtime: str | None, family: str | None, name: str, source: str | None) -> bool:
    if runtime == "dense_embedding":
        return True
    contract = FAMILIES.get(family or "")
    if contract is not None:
        # Rerankers and ColBERT retrievers answer /rerank with scores, never vectors.
        return contract.embedding
    hint = f"{name} {source or ''}"
    return bool(_DOCUMENT_HINTS.search(hint) or _IMAGE_HINTS.search(hint))


def embed_models(
    deployments: list[dict[str, Any]], store: list[dict[str, Any]]
) -> list[EmbedModel]:
    """Deployments usable on /v1/embeddings, each tagged by modality."""
    by_name = {str(entry.get("name")): entry for entry in store if isinstance(entry, dict)}
    models: dict[str, EmbedModel] = {}
    for record in deployments:
        if not isinstance(record, dict):
            continue
        spec = record.get("spec") or {}
        name = spec.get("name")
        if not name or name in models:
            continue
        launch = spec.get("launch") or {}
        runtime = launch.get("runtime")
        # Replicas and custom-named deployments keep the base store name as --alias.
        store_name = str(launch.get("alias") or name)
        entry = by_name.get(store_name) or by_name.get(str(name)) or {}
        family = entry.get("family")
        source = entry.get("source") or launch.get("model")
        if not _is_embedder(runtime, family, str(name), source):
            continue
        state = record.get("state")
        models[str(name)] = EmbedModel(
            name=str(name),
            store_name=store_name,
            family=family,
            runtime=runtime,
            modality=classify_modality(str(name), family, source),
            state=state,
            ready=state == "ready",
        )
    return sorted(models.values(), key=lambda m: (not m.ready, m.name))


async def list_embed_models() -> list[EmbedModel]:
    from docie_bench.inngest.serving_api import list_deployments, list_store

    try:
        deployments = await list_deployments()
    except Exception:  # noqa: BLE001 - control plane unreachable: nothing is listable
        deployments = []
    try:
        store = await list_store()
    except Exception:  # noqa: BLE001 - a store hiccup degrades tagging, not the list
        store = []
    return embed_models(
        deployments if isinstance(deployments, list) else [],
        store if isinstance(store, list) else [],
    )
