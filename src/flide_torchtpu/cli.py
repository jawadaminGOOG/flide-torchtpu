"""`flide-tpu` CLI: runs unmodified `OmniJev/Flide 0.1.22` cleanly on TorchTPU.

Installs minimal, non-invasive in-memory runtime guards for the 4 CUDA-only lines in
unmodified `flide==0.1.22` (never modifying installed package files on disk):
  1. `flide.runtime.online.Batcher._loop` (`online.py:280` unguarded `torch.cuda.set_device`)
  2. `flide.runtime.pack.pack` (`pack.py:108` -> `flide.kernels.attention.runs` top-level `import triton`)
  3. `flide.runtime.tp.launch` (`tp.py:196` hardcoded NCCL -> routes TPU devices to `launch_tpu_tp`)
  4. Registers `Qwen35Tpu` into `flide.backbones` for `qwen3_5` / `qwen3_5_text`.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import types

import numpy as np

from .backbones.qwen35 import Qwen35Tpu
from .device import is_tpu_device, launch_tpu_tp, synchronize

log = logging.getLogger("flide_torchtpu.cli")

_SHIMS_INSTALLED = False


def _pure_numpy_runs(ranges: np.ndarray, by_row: bool = False) -> int:
    """Pure-NumPy equivalent of `flide.kernels.attention.runs` (avoids top-level Triton import)."""
    if ranges.size == 0:
        return 0
    if not by_row and ranges.shape[0] == 4 and ranges.shape[1] != 4:
        lo1, hi1, lo2, hi2 = ranges[0], ranges[1], ranges[2], ranges[3]
    else:
        lo1, hi1, lo2, hi2 = ranges[:, 0], ranges[:, 1], ranges[:, 2], ranges[:, 3]
    key = np.where(lo1 < hi1, lo1 * 2 + (lo2 < hi2).astype(np.int64), -1)
    return int(1 + np.sum(key[1:] != key[:-1]))


def install_flide_tpu_shims() -> None:
    """Install in-memory runtime guards so unmodified `flide==0.1.22` runs on TPU devices."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        return
    _SHIMS_INSTALLED = True

    os.environ.setdefault("FLIDE_BACKEND", "tpu")

    # 1. Provide pure-NumPy `flide.kernels.attention.runs` if Triton is absent
    try:
        import triton  # noqa: F401
    except Exception:
        if "flide.kernels.attention" not in sys.modules:
            stub = types.ModuleType("flide.kernels.attention")
            stub.runs = _pure_numpy_runs  # type: ignore[attr-defined]
            sys.modules["flide.kernels.attention"] = stub

    # 2. Register Qwen35Tpu in flide.backbones
    try:
        from flide import backbones
        backbones.register(Qwen35Tpu)
    except Exception as exc:
        log.debug("flide.backbones not importable: %s", exc)
        return

    # 3. Guard `torch.cuda.set_device` inside Batcher._loop (online.py:280)
    try:
        import torch
        from flide.runtime import online

        _orig_set_device = torch.cuda.set_device

        def _safe_set_device(device):
            if is_tpu_device(device):
                tpu_mod = getattr(torch, "tpu", None)
                if tpu_mod is not None and hasattr(tpu_mod, "set_device"):
                    tpu_mod.set_device(device)
                return
            if torch.cuda.is_available():
                _orig_set_device(device)

        if not getattr(torch.cuda.set_device, "_flide_tpu_guarded", False):
            _safe_set_device._flide_tpu_guarded = True  # type: ignore[attr-defined]
            torch.cuda.set_device = _safe_set_device  # type: ignore[assignment]
        _ = online
    except Exception as exc:
        log.debug("online shim skipped: %s", exc)

    # 4. Route `flide.runtime.tp.launch` to `launch_tpu_tp` when device is TPU
    try:
        from flide.runtime import tp as flide_tp

        _orig_launch = flide_tp.launch

        def _dispatch_launch(model_type: str, model_dir: str, device: str, dtype: str, size: int, options: dict):
            if is_tpu_device(device):
                return launch_tpu_tp(model_type, model_dir, device, dtype, size, options)
            return _orig_launch(model_type, model_dir, device, dtype, size, options)

        flide_tp.launch = _dispatch_launch  # type: ignore[assignment]
    except Exception as exc:
        log.debug("tp shim skipped: %s", exc)

    # 5. Guard `torch.cuda.synchronize()` inside Engine.run_plans warmup (engine.py:531)
    try:
        import torch
        _orig_sync = torch.cuda.synchronize

        def _safe_sync(device=None):
            if device is not None and is_tpu_device(device):
                synchronize(device)
                return
            if torch.cuda.is_available():
                _orig_sync(device)
            else:
                synchronize()

        if not getattr(torch.cuda.synchronize, "_flide_tpu_guarded", False):
            _safe_sync._flide_tpu_guarded = True  # type: ignore[attr-defined]
            torch.cuda.synchronize = _safe_sync  # type: ignore[assignment]
    except Exception as exc:
        log.debug("sync shim skipped: %s", exc)


def main(argv: list[str] | None = None) -> None:
    install_flide_tpu_shims()
    args = list(sys.argv[1:] if argv is None else argv)
    # Default --device to tpu:0 for serve/verify/run when caller omitted --device
    if args and args[0] in ("serve", "verify", "run") and "--device" not in args:
        args.extend(["--device", "tpu:0"])
    from flide.cli import main as flide_main
    flide_main(args)


if __name__ == "__main__":
    main()
