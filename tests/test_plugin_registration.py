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


def test_pep562_active_entrypoint_respects_backend(monkeypatch):
    from importlib.metadata import entry_points
    import flide_torchtpu.backbones as bb_mod

    for ep_name in ("qwen3_5", "qwen3_5_text"):
        eps = list(entry_points(group="flide.backbones", name=ep_name))
        assert eps, f"{ep_name} entry point missing from package metadata (check pyproject.toml)"
        ep = eps[0]
        monkeypatch.setenv("FLIDE_BACKEND", "tpu")
        assert ep.load() is Qwen35Tpu

        monkeypatch.setenv("FLIDE_BACKEND", "cuda")
        with pytest.raises(ImportError, match="flide-torchtpu inactive"):
            ep.load()

    with pytest.raises(AttributeError):
        getattr(bb_mod, "NonExistentBackbone")


def test_is_tpu_available_false_when_no_tpu_devices(monkeypatch):
    from flide_torchtpu import is_tpu_available

    fake_torch_tpu = types.ModuleType("torch_tpu")
    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)
    assert is_tpu_available() is False
