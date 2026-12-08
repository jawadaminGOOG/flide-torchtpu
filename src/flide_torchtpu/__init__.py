"""Out-of-tree TorchTPU backend plugin for OmniJev/Flide."""
from __future__ import annotations

import os

__version__ = "0.3.0"


def is_tpu_available() -> bool:
    """Return True when torch_tpu is importable and at least one TPU device is visible."""
    try:
        import torch
        import torch_tpu  # noqa: F401
    except Exception:
        return False
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None and hasattr(tpu_mod, "is_available"):
        try:
            return bool(tpu_mod.is_available())
        except Exception:
            return False
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "current_accelerator"):
        try:
            cur = acc.current_accelerator()
            if cur is not None and cur.type == "tpu":
                return int(acc.device_count()) > 0
        except Exception:
            return False
    return False


def is_tpu_backend_enabled() -> bool:
    """True when TPU backend should register for flide.backbones."""
    forced = os.environ.get("FLIDE_BACKEND", "").strip().lower()
    if forced == "cuda":
        return False
    if forced in ("tpu", "torchtpu"):
        return True
    return is_tpu_available()


def has_vllm_torchtpu_gdn() -> bool:
    """True when vllm_torchtpu's Pallas GDN v3 kernel with compatible signature is importable."""
    if os.environ.get("FLIDE_TPU_GDN_IMPL", "").strip().lower() in ("scan", "lax_scan", "torch"):
        return False
    try:
        import inspect
        from torch_tpu._internal import pallas  # noqa: F401
        from vllm_torchtpu.kernels.gdn.v3 import wrapper  # noqa: F401
        fn = getattr(wrapper, "fused_conv1d_gdn", None)
        if fn is None:
            return False
        params = set(inspect.signature(fn).parameters)
        has_state_arg = ("states" in params) or ({"conv_state", "recurrent_state"} <= params)
        return has_state_arg and ({"query_start_loc", "state_indices", "distribution"} <= params)
    except Exception:
        return False


def has_vllm_torchtpu_fp8() -> bool:
    """True when vllm_torchtpu's TPU FP8 quantized_matmul op is importable."""
    if os.environ.get("FLIDE_TPU_FP8_IMPL", "").strip().lower() in ("xla", "torch"):
        return False
    try:
        from vllm_torchtpu.layers.vllm.linear_common import quantized_matmul  # noqa: F401
        return True
    except Exception:
        return False


__all__ = [
    "__version__",
    "has_vllm_torchtpu_fp8",
    "has_vllm_torchtpu_gdn",
    "is_tpu_available",
    "is_tpu_backend_enabled",
]
