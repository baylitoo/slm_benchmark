"""torch.jit.script pass-through for torch builds that dropped it."""

from __future__ import annotations

import sys
import types

import pytest

from docie_bench.torch_compat import ensure_torch_jit_script


def _fake_torch(monkeypatch: pytest.MonkeyPatch, jit: types.SimpleNamespace) -> None:
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(jit=jit, __version__="2.16.0"))


def test_missing_script_becomes_a_pass_through_decorator(monkeypatch: pytest.MonkeyPatch) -> None:
    jit = types.SimpleNamespace(_script=object())
    _fake_torch(monkeypatch, jit)
    ensure_torch_jit_script()

    @jit.script
    def double(x: int) -> int:
        return x * 2

    assert double(21) == 42
    module = object()
    assert jit.script(module) is module


def test_an_existing_script_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    def real(obj: object) -> object:
        return obj

    jit = types.SimpleNamespace(script=real)
    _fake_torch(monkeypatch, jit)
    ensure_torch_jit_script()
    assert jit.script is real
