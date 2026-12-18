"""Vela decision encoders (vllm-sr/vela3.1-*) behind the encoder shim.

A Vela package is a safetensors snapshot plus its own Python (``vela3_encoder``,
``render31``, ``vela3_schema``, the UltraBERT modeling code). Loading it runs
that Python on the serving node, so the backend refuses unless the deployment
was launched with ``--trust-remote-code``.

One forward pass answers ``system_one(state, questions)``: ``choice`` and
``noul`` decisions with a probability per option, router ``choice``/``set``
questions, and ``span`` questions (personal data, unsupported claims) with
character offsets. The same call shape as llama-server's ``/systemone``.
"""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path
from typing import Any

ENTRY_MODULE = "vela3_encoder"


class RemoteCodeNotTrustedError(RuntimeError):
    pass


def is_vela_snapshot(model_path: str) -> bool:
    return (Path(model_path) / f"{ENTRY_MODULE}.py").is_file()


def _load_engine(model_path: str) -> Any:
    path = str(Path(model_path).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    module = importlib.import_module(ENTRY_MODULE)
    return module.Vela3Encoder.load(path, device="cpu")


class VelaBackend:
    """``system_one`` for /v1/systemone, ``predict`` (span labels) for the chat
    surface. ``engine`` is an injection seam for tests."""

    zero_shot = True

    def __init__(
        self, model_id: str, *, trust_remote_code: bool = False, engine: Any = None
    ) -> None:
        self.model_id = model_id
        if engine is None:
            if not trust_remote_code:
                raise RemoteCodeNotTrustedError(
                    f"{model_id} is a Vela package: loading it executes the repo's own "
                    "Python. Deploy it with the encoder_vela family (which launches "
                    "with --trust-remote-code) only if you trust that code."
                )
            if not is_vela_snapshot(model_id):
                raise RuntimeError(
                    f"{model_id} has no {ENTRY_MODULE}.py; not a Vela package snapshot"
                )
            engine = _load_engine(model_id)
        self._engine = engine
        # The engine keeps per-call span state (span_ev.last); requests run in
        # worker threads, so one call at a time.
        self._lock = threading.Lock()

    def system_one(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            result: dict[str, Any] = self._engine.system_one(state, questions)
        return result

    def predict(self, text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
        del threshold  # Vela applies its own per-label-set thresholds
        question = {"type": "span", "criteria": dict.fromkeys(labels)}
        answer = self.system_one(text, {"spans": question})["answers"]["spans"]
        if answer.get("error"):
            raise ValueError(answer.get("message") or answer["error"])
        return [
            {
                "type": span.get("label"),
                "value": span.get("text"),
                "start": span.get("start"),
                "end": span.get("end"),
                "score": span.get("score"),
            }
            for span in answer.get("spans") or []
        ]
