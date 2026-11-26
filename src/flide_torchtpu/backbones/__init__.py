"""Flide backbone entry points provided by flide-torchtpu."""
from __future__ import annotations

from .. import is_tpu_backend_enabled
from .qwen35 import Qwen35Tpu


def register_qwen35():
    """Entry-point target for `[project.entry-points."flide.backbones"]`.

    Returns `Qwen35Tpu` when TPU is available (or `FLIDE_BACKEND=tpu`),
    otherwise raises a benign skip so CUDA hosts continue using built-in `Qwen35`.
    """
    if not is_tpu_backend_enabled():
        raise RuntimeError("TPU backend disabled (no TPU detected and FLIDE_BACKEND != tpu)")
    return Qwen35Tpu


__all__ = ["Qwen35Tpu", "register_qwen35"]
