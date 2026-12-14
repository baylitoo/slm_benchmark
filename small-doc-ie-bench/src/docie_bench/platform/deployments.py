"""Live serving deployments as the product routes read them.

Thin public wrappers over ``serving.profile_resolver`` so platform modules do
not import its private helpers, plus the encoder kind of a deployment
(PII analyzer or text classifier).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

ClassifierKind = Literal["classifier", "gliclass"]

CLASSIFIER_FAMILIES: dict[str, ClassifierKind] = {
    "encoder_classifier": "classifier",
    "encoder_gliclass": "gliclass",
}
_CLASSIFIER_BACKENDS: dict[str, ClassifierKind] = {
    "classifier": "classifier",
    "sequence_classification": "classifier",
    "gliclass": "gliclass",
}


def is_live(record: Any) -> bool:
    """Whether a deployment record is actually serving."""
    from docie_bench.serving import profile_resolver

    return bool(profile_resolver._is_live(record))


def live_deployments(records: Sequence[Any] | None = None) -> list[Any]:
    """Deployment records that are serving now (read fresh from disk)."""
    from docie_bench.serving import profile_resolver

    rows = list(records) if records is not None else profile_resolver._default_live_deployments()
    return [record for record in rows if is_live(record)]


def is_encoder(record: Any) -> bool:
    from docie_bench.serving.runtime import RuntimeKind

    return bool(record.spec.launch.runtime == RuntimeKind.ENCODER)


def _backend_arg(extra_args: Sequence[str]) -> str | None:
    args = list(extra_args or ())
    for index, arg in enumerate(args):
        if arg == "--backend" and index + 1 < len(args):
            return str(args[index + 1]).strip().lower()
        if str(arg).startswith("--backend="):
            return str(arg).split("=", 1)[1].strip().lower()
    return None


def _store_family(name: str) -> str | None:
    """Family of a model-store entry, None when the store cannot say.

    Reads the store index directly: opening a ``ModelStore`` creates its
    directory, and a lookup must not.
    """
    try:
        from docie_bench.serving.paths import model_store_root

        index = json.loads((model_store_root() / "index.json").read_text(encoding="utf-8"))
        family = index[name]["family"]
    except Exception:  # noqa: BLE001 - no store, unknown entry: fall through to the name
        return None
    return str(family) if family else None


def classifier_kind_of_model(*names: str | None) -> ClassifierKind | None:
    """Classifier kind from store families, then from the model id."""
    from docie_bench.encoders.classification import classifier_kind_from_id

    known = [name for name in names if name]
    for name in known:
        kind = CLASSIFIER_FAMILIES.get(_store_family(name.removeprefix("store:")) or "")
        if kind:
            return kind
    for name in known:
        guessed = classifier_kind_from_id(name)
        if guessed in _CLASSIFIER_BACKENDS:
            return _CLASSIFIER_BACKENDS[guessed]
    return None


def classifier_kind(record: Any) -> ClassifierKind | None:
    """``classifier`` (fixed-head) or ``gliclass`` (zero-shot) for a text-classifier
    deployment, None for anything else.

    A store deploy carries its family's backend as ``--backend``; a deployment
    launched without one is read from its store entry, then from its model id.
    """
    launch = record.spec.launch
    if not is_encoder(record):
        return None
    backend = _backend_arg(getattr(launch, "extra_args", ()))
    if backend and backend != "auto":
        return _CLASSIFIER_BACKENDS.get(backend)
    return classifier_kind_of_model(launch.alias, launch.model, record.spec.name)


def encoder_deployments(records: Sequence[Any] | None = None) -> list[dict[str, str]]:
    """Every live encoder deployment (analyzers and classifiers), by name."""
    return sorted(
        (
            {"name": r.spec.name, "model": r.spec.launch.model}
            for r in live_deployments(records)
            if is_encoder(r)
        ),
        key=lambda m: m["name"],
    )


def classifier_deployments(records: Sequence[Any] | None = None) -> list[dict[str, str]]:
    """Live text-classifier deployments (families ``encoder_classifier`` and
    ``encoder_gliclass``): ``name``, ``alias`` and ``kind``."""
    found: list[dict[str, str]] = []
    for record in live_deployments(records):
        kind = classifier_kind(record)
        if kind:
            found.append(
                {"name": record.spec.name, "alias": record.spec.launch.alias, "kind": kind}
            )
    return sorted(found, key=lambda m: m["name"])


def classifier_kind_for(selector: str, *, model: str | None = None) -> ClassifierKind | None:
    """Classifier kind of the deployment a selector names (a deployment, a
    profile or ``store:<name>``); ``model`` is the resolved served model id."""
    try:
        records = live_deployments()
    except Exception:  # noqa: BLE001 - unreadable serving state: go by name
        records = []
    for record in records:
        if record.spec.name == selector:
            return classifier_kind(record)
    return classifier_kind_of_model(selector, model)
