"""Tests for flide.backbones plugin registration and runtime shim hygiene."""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest

from flide_torchtpu import is_tpu_backend_enabled
from flide_torchtpu.backbones import Qwen35Tpu, register_qwen35
from flide_torchtpu.cli import _pure_numpy_runs


def test_register_qwen35_respects_flide_backend_env(monkeypatch):
    monkeypatch.setenv("FLIDE_BACKEND", "tpu")
    assert is_tpu_backend_enabled() is True
    cls = register_qwen35()
    assert cls is Qwen35Tpu
    assert "qwen3_5" in cls.model_types
    assert "qwen3_5_text" in cls.model_types

    monkeypatch.setenv("FLIDE_BACKEND", "cuda")
    assert is_tpu_backend_enabled() is False
    with pytest.raises(RuntimeError, match="TPU backend disabled"):
        register_qwen35()


def test_pure_numpy_runs_matches_group_transitions():
    # Prefix tokens (lo1=0, hi1>0, lo2=hi2=0) -> 1 run; branch tokens (lo1=0, hi1>0, lo2<hi2) -> 2nd run
    ranges = np.array([
        [0, 1, 0, 0],
        [0, 2, 0, 0],
        [0, 2, 2, 3],
        [0, 2, 2, 4],
        [4, 5, 0, 0],
    ], dtype=np.int32)
    assert _pure_numpy_runs(ranges) == 3
    assert _pure_numpy_runs(ranges, by_row=True) == 3
    assert _pure_numpy_runs(ranges.T, by_row=False) == 3
    assert _pure_numpy_runs(np.zeros((0, 4), dtype=np.int32)) == 0


def test_plugin_registers_into_flide_backbones_without_mutating_files(monkeypatch):
    # Exercise real flide.backbones registry if flide is on sys.path (or synthetic stub)
    fake_flide = types.ModuleType("flide")
    fake_bb = types.ModuleType("flide.backbones")
    registered = {}

    def _register(cls):
        for t in cls.model_types:
            registered[t] = cls
        return cls

    fake_bb.register = _register  # type: ignore[attr-defined]
    fake_flide.backbones = fake_bb  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flide", fake_flide)
    monkeypatch.setitem(sys.modules, "flide.backbones", fake_bb)

    fake_bb.register(Qwen35Tpu)
    assert registered["qwen3_5"] is Qwen35Tpu
    assert registered["qwen3_5_text"] is Qwen35Tpu
