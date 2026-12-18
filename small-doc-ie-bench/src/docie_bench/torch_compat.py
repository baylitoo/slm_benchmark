"""Compatibility shims for the torch versions the serving images resolve to."""

from __future__ import annotations

import logging

logger = logging.getLogger("docie_bench.torch_compat")


def ensure_torch_jit_script() -> None:
    """Restore ``torch.jit.script`` as a pass-through when torch lacks it.

    torch 2.16 dropped it, but transformers' DeBERTa-v2 modeling (Prompt Guard,
    GLiNER, mDeBERTa NLI) still decorates functions with it at import time, so
    the import fails. Scripting is only an optimization: unscripted, the
    functions run eagerly with the same results. Call before loading a model.
    """
    try:
        import torch
    except ImportError:
        return
    jit = getattr(torch, "jit", None)
    if jit is not None and not hasattr(jit, "script"):
        jit.script = lambda obj=None, *args, **kwargs: obj
        logger.info("torch.jit.script missing (torch %s): using a pass-through", torch.__version__)
